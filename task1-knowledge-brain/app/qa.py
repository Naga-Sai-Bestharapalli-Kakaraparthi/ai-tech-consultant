"""Question answering, escalation to human tasks, and /learn memory updates."""

from __future__ import annotations

import time
from typing import Any

from app import db
from app.config import Settings
from app.llm import LLMError, RateLimitedLLMClient

QA_SYSTEM_PROMPT = """You are the Knowledge Brain for an AI Tech Consultant.
Answer the user's question ONLY using the provided Context (Expert Learned Q&A and Sitemap Pages).
Rules:
1. Prioritise Expert Learned Q&A when it directly answers the question.
2. Never invent prices, policies, features, or URLs not present in the Context.
3. If the Context does not contain enough information, set "needs_human": true and "confidence": 0.2.
4. Respond strictly as a JSON object with keys:
   - "answer": string (clear, concise, helpful answer or polite explanation of what is missing)
   - "confidence": number between 0.0 and 1.0
   - "needs_human": boolean
   - "reason": string (brief justification)
"""


def _build_context_block(
    learned_hits: list[dict[str, Any]], page_hits: list[dict[str, Any]]
) -> tuple[str, list[dict[str, str]]]:
    """Format retrieved records into prompt text and clean source citations."""
    sections: list[str] = []
    sources: list[dict[str, str]] = []

    for item in learned_hits:
        sections.append(
            f"[Expert Q&A #{item['id']}]\nQ: {item['question']}\nA: {item['answer']}"
        )
        sources.append(
            {
                "type": "learned_qa",
                "id": str(item["id"]),
                "title": item["question"][:100],
                "url": f"learned://qa/{item['id']}",
            }
        )

    for page in page_hits:
        snippet = page["content"][:1800]
        img_part = f"\nImages: {page['image_notes'][:500]}" if page["image_notes"] else ""
        sections.append(
            f"[Page: {page['title'] or page['url']}]\nURL: {page['url']}\n"
            f"Summary: {page['meta_description']}\nContent: {snippet}{img_part}"
        )
        sources.append(
            {
                "type": "page",
                "id": str(page["id"]),
                "title": page["title"] or page["url"],
                "url": page["url"],
            }
        )

    return "\n\n".join(sections), sources


async def answer_question(
    settings: Settings,
    llm_client: RateLimitedLLMClient,
    *,
    question: str,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Retrieve relevant knowledge, ask LLM for a grounded answer, or escalate."""
    started = time.perf_counter()
    cleaned_q = question.strip()

    learned_hits = db.search_learned_qa(settings.db_path, cleaned_q, limit=3)
    page_hits = db.search_pages(settings.db_path, cleaned_q, limit=4)
    context_text, sources = _build_context_block(learned_hits, page_hits)

    # Short-circuit if we have zero matching documents so we don't waste free-tier quota.
    if not sources:
        task_id = db.create_human_task(
            settings.db_path,
            question=cleaned_q,
            context_summary="No matching pages or learned Q&A found in local SQLite.",
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "question": cleaned_q,
            "answer": (
                "I do not have enough verified information in the knowledge base to "
                "answer this reliably. I have logged a task for human review."
            ),
            "sources": [],
            "confidence": 0.0,
            "needs_human": True,
            "human_task_id": task_id,
            "reason": "no_matching_context",
            "model_used": "none (retrieval_miss)",
            "provider": "local",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "latency_ms": latency_ms,
        }

    user_prompt = f"Question: {cleaned_q}\n\nContext:\n{context_text}"

    try:
        llm_res = await llm_client.generate_json(
            system_prompt=QA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            model_override=model_override,
        )
    except LLMError as exc:
        task_id = db.create_human_task(
            settings.db_path,
            question=cleaned_q,
            context_summary=f"LLM unavailable ({exc}); retrieved {len(sources)} sources.",
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "question": cleaned_q,
            "answer": (
                "Knowledge sources were found, but the AI model could not generate a "
                f"response right now ({exc}). Logged for human review."
            ),
            "sources": sources,
            "confidence": 0.0,
            "needs_human": True,
            "human_task_id": task_id,
            "reason": f"llm_error: {exc}",
            "model_used": model_override or settings.gemini_model,
            "provider": "error",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "latency_ms": latency_ms,
        }

    raw_data = llm_res.data
    answer_text = str(raw_data.get("answer", "")).strip()
    try:
        confidence = max(0.0, min(1.0, float(raw_data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    needs_human = bool(raw_data.get("needs_human", False)) or (
        confidence < settings.confidence_threshold
    ) or not answer_text

    human_task_id: int | None = None
    if needs_human:
        human_task_id = db.create_human_task(
            settings.db_path,
            question=cleaned_q,
            context_summary=f"Low confidence ({confidence:.2f}): {raw_data.get('reason', '')}",
        )

    total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "question": cleaned_q,
        "answer": answer_text or "Escalated for human review.",
        "sources": sources,
        "confidence": round(confidence, 3),
        "needs_human": needs_human,
        "human_task_id": human_task_id,
        "reason": str(raw_data.get("reason", "")),
        "model_used": llm_res.model_used,
        "provider": llm_res.provider,
        "prompt_tokens": llm_res.prompt_tokens,
        "completion_tokens": llm_res.completion_tokens,
        "estimated_cost_usd": llm_res.estimated_cost_usd,
        "latency_ms": total_latency_ms,
    }


def learn_answer(
    settings: Settings,
    *,
    question: str,
    answer: str,
    tags: list[str] | None = None,
    human_task_id: int | None = None,
) -> dict[str, Any]:
    """Save an expert answer into SQLite memory and close any linked human task."""
    qa_id, resolved_id = db.insert_learned_qa(
        settings.db_path,
        question=question.strip(),
        answer=answer.strip(),
        tags=tags,
        human_task_id=human_task_id,
    )
    return {
        "status": "learned",
        "qa_id": qa_id,
        "resolved_human_task_id": resolved_id,
    }
