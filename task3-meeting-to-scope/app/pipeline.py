"""Multi-step / multi-agent Meeting-to-Scope pipeline.

Pipeline stages:
1. Chunk long transcripts safely.
2. Scoping Agent + Task 1 HTTP Product-Fit Checker (built-in setting vs. custom code).
3. Estimator Agent (developer tasks + min/likely/max hours + cost range).
4. Proposal Agent (structured + markdown client-ready proposal).
5. Follow-up Change Detector (separates changed existing, newly added, and out-of-scope extras).
All outputs start as `pending_approval` until a human reviewer approves them.
"""

from __future__ import annotations

import json
import time
from typing import Any

from app import db
from app.config import Settings
from app.llm import RateLimitedLLMClient
from app.task1_client import HttpTask1Client

EXTRACT_SYSTEM_PROMPT = """You are Agent 1 (Scoping Analyst) for an AI Tech Consulting agency.
Extract concrete client requirements from the meeting transcript chunk.
Return strictly JSON:
{
  "project_summary": "1-2 sentence summary",
  "requirements": [
    {
      "name": "short requirement title",
      "description": "specific details mentioned by client",
      "knowledge_query": "short question to check if this already exists as a built-in product feature/setting",
      "explicitly_out_of_scope": false
    }
  ],
  "constraints": ["timeline, budget, compliance, or tech constraints"],
  "open_questions": ["questions needing clarification"]
}"""

ESTIMATE_SYSTEM_PROMPT = """You are Agent 2 (Technical Lead & Estimator).
Given verified requirements (each tagged with Task 1 product-fit: built_in_setting, partial_config, or custom_code),
break the work into concrete developer/consultant tasks with realistic hour estimates.
Rules:
1. NEVER estimate custom software development hours for items marked `built_in_setting` — those only need configuration/testing hours (typically 1-4 hours).
2. `partial_config` items need configuration plus small template/CSS/webhook work (typically 3-10 hours).
3. `custom_code` items need architecture, coding, and QA hours.
Return strictly JSON:
{
  "tasks": [
    {
      "task_name": "...",
      "requirement_name": "...",
      "fit_type": "built_in_setting | partial_config | custom_code",
      "role": "Consultant | Backend Dev | Frontend Dev | QA",
      "hours_min": 2,
      "hours_likely": 3,
      "hours_max": 5,
      "assumptions": "...",
      "risks": "..."
    }
  ],
  "out_of_scope_assumptions": ["items explicitly excluded from fixed scope"]
}"""

PROPOSAL_SYSTEM_PROMPT = """You are Agent 3 (Consulting Engagement Partner) writing a client-ready proposal.
Given the verified Scope of Work, hour breakdown, and investment range, return strictly JSON:
{
  "executive_summary": "concise 2-4 sentence summary",
  "deliverables": ["bullet deliverable 1", "bullet deliverable 2"],
  "timeline_weeks": "e.g. 3-4 weeks",
  "investment_summary": "clear summary of estimated hours and USD range",
  "out_of_scope_exclusions": ["exclusion 1", "exclusion 2"],
  "next_steps": ["Approve scope", "Kickoff deposit", "Grant staging access"],
  "markdown_proposal": "clean client-ready markdown proposal text"
}"""

FOLLOWUP_SYSTEM_PROMPT = """You are the Follow-Up Change Detector Agent.
Compare a follow-up meeting transcript against the Baseline Scope of Work.
Classify EVERY item discussed in the follow-up meeting into one of three distinct lists:
1. "changed_existing": an item already in the Baseline Scope whose specification, scale, or acceptance criteria changed.
2. "newly_added": a small addition or configuration tweak clearly folded into the current project.
3. "out_of_scope_extra": a major new feature, separate platform (e.g. mobile app), or net-new integration outside the original agreement that MUST be quoted separately as a Change Order.

Return strictly JSON:
{
  "summary": "1-2 sentence summary of the follow-up meeting",
  "changed_existing": [
    {
      "item": "...",
      "previous_spec": "...",
      "new_spec": "...",
      "delta_hours": 4,
      "fit_type": "built_in_setting | partial_config | custom_code"
    }
  ],
  "newly_added": [
    {
      "item": "...",
      "description": "...",
      "fit_type": "built_in_setting | partial_config | custom_code",
      "estimated_hours": 3,
      "reason": "..."
    }
  ],
  "out_of_scope_extra": [
    {
      "item": "...",
      "why_extra": "...",
      "extra_hours": 40,
      "fit_type": "custom_code"
    }
  ]
}"""


def chunk_transcript(
    transcript: str, chunk_chars: int = 6000, overlap: int = 400
) -> list[str]:
    """Split a long transcript into clean overlapping chunks along line boundaries."""
    cleaned = transcript.strip()
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(length, start + chunk_chars)
        if end < length:
            nl = cleaned.rfind("\n", start + chunk_chars // 2, end)
            if nl > start:
                end = nl + 1
        chunks.append(cleaned[start:end].strip())
        if end >= length:
            break
        start = max(start + 1, end - overlap)
    return chunks


def _classify_fit(task1_resp: dict[str, Any]) -> str:
    """Map Task 1 confidence and needs_human into built-in vs custom fit."""
    needs_human = bool(task1_resp.get("needs_human", True))
    try:
        conf = float(task1_resp.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0

    if not needs_human and conf >= 0.65:
        return "built_in_setting"
    if not needs_human and conf >= 0.45:
        return "partial_config"
    return "custom_code"


async def _check_requirements_against_task1(
    requirements: list[dict[str, Any]],
    task1_client: HttpTask1Client,
    *,
    max_checks: int,
    model_override: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Ask Task 1 over HTTP whether each requirement is already a built-in feature."""
    checked: list[dict[str, Any]] = []
    task1_cost = 0.0

    for idx, req in enumerate(requirements):
        name = str(req.get("name", "")).strip()
        desc = str(req.get("description", "")).strip()
        query = str(req.get("knowledge_query", "")).strip() or f"{name}: {desc}"

        if idx < max_checks:
            t1 = await task1_client.ask(query[:400], model_override=model_override)
            task1_cost += float(t1.get("estimated_cost_usd", 0.0) or 0.0)
            fit_type = _classify_fit(t1)
            evidence = str(t1.get("answer", ""))[:300]
            sources = t1.get("sources", [])
            confidence = float(t1.get("confidence", 0.0) or 0.0)
        else:
            fit_type = "custom_code"
            evidence = "Skipped Task 1 check (max_task1_checks cap reached)."
            sources = []
            confidence = 0.0

        checked.append(
            {
                "name": name,
                "description": desc,
                "knowledge_query": query,
                "explicitly_out_of_scope": bool(req.get("explicitly_out_of_scope", False)),
                "fit_type": fit_type,
                "task1_confidence": confidence,
                "task1_evidence": evidence,
                "task1_sources": sources,
            }
        )
    return checked, task1_cost


def _sum_task_hours(
    tasks: list[dict[str, Any]], hourly_rate: float
) -> tuple[float, float, float, float]:
    """Compute min, max, likely hours and USD estimate from task breakdown."""
    h_min = sum(float(t.get("hours_min", 0) or 0) for t in tasks)
    h_likely = sum(float(t.get("hours_likely", 0) or 0) for t in tasks)
    h_max = sum(float(t.get("hours_max", 0) or 0) for t in tasks)
    est_cost = round(h_likely * hourly_rate, 2)
    return round(h_min, 1), round(h_max, 1), round(h_likely, 1), est_cost


async def run_initial_scope_pipeline(
    settings: Settings,
    llm: RateLimitedLLMClient,
    task1_client: HttpTask1Client,
    *,
    client_name: str,
    project_name: str,
    meeting_title: str,
    transcript: str,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Run the 3-step initial Meeting -> Scope -> Estimate -> Proposal pipeline."""
    started = time.perf_counter()
    llm_cost = 0.0
    model_used = model_override or settings.gemini_model

    project_id = db.create_project(settings.db_path, client_name, project_name)
    meeting_id = db.create_meeting(
        settings.db_path,
        project_id=project_id,
        meeting_type="initial",
        title=meeting_title,
        transcript=transcript,
    )

    # Step 1: Chunk long transcripts and extract requirements
    chunks = chunk_transcript(transcript, chunk_chars=settings.transcript_chunk_chars)
    merged_reqs: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    constraints: list[str] = []
    open_questions: list[str] = []
    summaries: list[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        res = await llm.generate_json(
            system_prompt=EXTRACT_SYSTEM_PROMPT,
            user_prompt=(
                f"Project: {project_name} (Client: {client_name})\n"
                f"Chunk {idx}/{len(chunks)}:\n{chunk}"
            ),
            model_override=model_override,
        )
        llm_cost += res.estimated_cost_usd
        model_used = res.model_used
        if res.data.get("project_summary"):
            summaries.append(str(res.data["project_summary"]))
        for req in res.data.get("requirements", []) or []:
            if not isinstance(req, dict):
                continue
            r_name = str(req.get("name", "")).strip()
            key = r_name.lower()
            if r_name and key not in seen_names:
                seen_names.add(key)
                merged_reqs.append(req)
        for c in res.data.get("constraints", []) or []:
            c_str = str(c).strip()
            if c_str and c_str not in constraints:
                constraints.append(c_str)
        for q in res.data.get("open_questions", []) or []:
            q_str = str(q).strip()
            if q_str and q_str not in open_questions:
                open_questions.append(q_str)

    # Step 1b: Check each requirement against Task 1 over HTTP
    verified_reqs, t1_cost = await _check_requirements_against_task1(
        merged_reqs,
        task1_client,
        max_checks=settings.max_task1_checks_per_meeting,
        model_override=model_override,
    )
    llm_cost += t1_cost

    in_scope = [r for r in verified_reqs if not r["explicitly_out_of_scope"]]
    excluded_reqs = [r for r in verified_reqs if r["explicitly_out_of_scope"]]

    # Step 2: Estimator Agent
    est_res = await llm.generate_json(
        system_prompt=ESTIMATE_SYSTEM_PROMPT,
        user_prompt=json.dumps(
            {
                "project_name": project_name,
                "hourly_rate_usd": settings.hourly_rate_usd,
                "in_scope_requirements": in_scope,
                "constraints": constraints,
            },
            indent=2,
        ),
        model_override=model_override,
    )
    llm_cost += est_res.estimated_cost_usd
    model_used = est_res.model_used

    tasks = list(est_res.data.get("tasks", []) or [])
    out_of_scope_notes = [
        str(x) for x in (est_res.data.get("out_of_scope_assumptions", []) or [])
    ]
    for ex in excluded_reqs:
        out_of_scope_notes.append(f"{ex['name']}: {ex['description']}")

    h_min, h_max, h_likely, est_cost_usd = _sum_task_hours(
        tasks, settings.hourly_rate_usd
    )

    scope_obj = {
        "project_summary": " ".join(summaries).strip(),
        "chunks_processed": len(chunks),
        "in_scope_items": in_scope,
        "constraints": constraints,
        "open_questions": open_questions,
        "out_of_scope_assumptions": out_of_scope_notes,
    }

    # Step 3: Proposal Agent
    prop_res = await llm.generate_json(
        system_prompt=PROPOSAL_SYSTEM_PROMPT,
        user_prompt=json.dumps(
            {
                "client_name": client_name,
                "project_name": project_name,
                "scope": scope_obj,
                "tasks": tasks,
                "totals": {
                    "hours_min": h_min,
                    "hours_likely": h_likely,
                    "hours_max": h_max,
                    "hourly_rate_usd": settings.hourly_rate_usd,
                    "estimated_cost_usd": est_cost_usd,
                },
            },
            indent=2,
        ),
        model_override=model_override,
    )
    llm_cost += prop_res.estimated_cost_usd
    model_used = prop_res.model_used

    total_latency = round((time.perf_counter() - started) * 1000, 2)
    scope_id = db.insert_scope_version(
        settings.db_path,
        project_id=project_id,
        meeting_id=meeting_id,
        version_number=1,
        is_followup=False,
        scope=scope_obj,
        tasks=tasks,
        proposal=prop_res.data,
        followup_diff={},
        total_hours_min=h_min,
        total_hours_max=h_max,
        total_hours_likely=h_likely,
        estimated_cost_usd=est_cost_usd,
        llm_cost_usd=round(llm_cost, 8),
        latency_ms=total_latency,
        model_used=model_used,
    )

    return {
        "project_id": project_id,
        "meeting_id": meeting_id,
        "scope_version": db.get_scope_version(settings.db_path, scope_id),
    }


async def run_followup_scope_pipeline(
    settings: Settings,
    llm: RateLimitedLLMClient,
    task1_client: HttpTask1Client,
    *,
    project_id: int,
    meeting_title: str,
    transcript: str,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Detect changes from a follow-up meeting against an existing project scope."""
    project = db.get_project(settings.db_path, project_id)
    if not project:
        raise ValueError(f"Project {project_id} not found")

    baseline = db.get_latest_scope_for_project(settings.db_path, project_id)
    if not baseline:
        raise ValueError(f"Project {project_id} has no baseline scope version yet")

    started = time.perf_counter()
    llm_cost = 0.0
    model_used = model_override or settings.gemini_model

    meeting_id = db.create_meeting(
        settings.db_path,
        project_id=project_id,
        meeting_type="followup",
        title=meeting_title,
        transcript=transcript,
    )

    # Chunk transcript if needed (for very long follow-up calls)
    chunks = chunk_transcript(transcript, chunk_chars=settings.transcript_chunk_chars)
    condensed_transcript = "\n\n".join(chunks)

    # Step 1: Detect changed / newly added / out-of-scope extra items
    diff_res = await llm.generate_json(
        system_prompt=FOLLOWUP_SYSTEM_PROMPT,
        user_prompt=json.dumps(
            {
                "project_name": project["project_name"],
                "baseline_scope": baseline["scope"],
                "baseline_tasks": baseline["tasks"],
                "followup_transcript": condensed_transcript,
            },
            indent=2,
        ),
        model_override=model_override,
    )
    llm_cost += diff_res.estimated_cost_usd
    model_used = diff_res.model_used

    changed_existing = list(diff_res.data.get("changed_existing", []) or [])
    newly_added = list(diff_res.data.get("newly_added", []) or [])
    out_of_scope_extra = list(diff_res.data.get("out_of_scope_extra", []) or [])

    # Step 1b: Check newly added & out-of-scope items against Task 1 over HTTP
    for item in newly_added[: settings.max_task1_checks_per_meeting]:
        if isinstance(item, dict):
            q = f"{item.get('item', '')}: {item.get('description', '')}"
            t1 = await task1_client.ask(q[:400], model_override=model_override)
            llm_cost += float(t1.get("estimated_cost_usd", 0.0) or 0.0)
            item["fit_type"] = _classify_fit(t1)
            item["task1_sources"] = t1.get("sources", [])

    for extra in out_of_scope_extra:
        if isinstance(extra, dict):
            hrs = float(extra.get("extra_hours", 0) or 0)
            extra["extra_cost_usd"] = round(hrs * settings.hourly_rate_usd, 2)

    followup_diff = {
        "baseline_version": baseline["version_number"],
        "summary": str(diff_res.data.get("summary", "")),
        "changed_existing": changed_existing,
        "newly_added": newly_added,
        "out_of_scope_extra": out_of_scope_extra,
    }

    # Step 2: Re-estimate delta / updated tasks
    est_res = await llm.generate_json(
        system_prompt=ESTIMATE_SYSTEM_PROMPT,
        user_prompt=json.dumps(
            {
                "project_name": project["project_name"],
                "hourly_rate_usd": settings.hourly_rate_usd,
                "baseline_tasks": baseline["tasks"],
                "followup_changes": {
                    "changed_existing": changed_existing,
                    "newly_added": newly_added,
                },
                "note": "Produce the updated full project task breakdown (excluding out_of_scope_extra which are quoted separately).",
            },
            indent=2,
        ),
        model_override=model_override,
    )
    llm_cost += est_res.estimated_cost_usd
    model_used = est_res.model_used

    tasks = list(est_res.data.get("tasks", []) or [])
    h_min, h_max, h_likely, est_cost_usd = _sum_task_hours(
        tasks, settings.hourly_rate_usd
    )

    updated_scope = {
        **baseline["scope"],
        "followup_summary": followup_diff["summary"],
        "changed_existing": changed_existing,
        "newly_added": newly_added,
        "out_of_scope_extra": out_of_scope_extra,
    }

    # Step 3: Revised Proposal + Change Order section
    prop_res = await llm.generate_json(
        system_prompt=PROPOSAL_SYSTEM_PROMPT,
        user_prompt=json.dumps(
            {
                "client_name": project["client_name"],
                "project_name": f"{project['project_name']} (Revision / Change Order)",
                "scope": updated_scope,
                "followup_diff": followup_diff,
                "tasks": tasks,
                "totals": {
                    "hours_min": h_min,
                    "hours_likely": h_likely,
                    "hours_max": h_max,
                    "hourly_rate_usd": settings.hourly_rate_usd,
                    "estimated_cost_usd": est_cost_usd,
                },
            },
            indent=2,
        ),
        model_override=model_override,
    )
    llm_cost += prop_res.estimated_cost_usd
    model_used = prop_res.model_used

    next_ver = db.get_next_version_number(settings.db_path, project_id)
    total_latency = round((time.perf_counter() - started) * 1000, 2)
    scope_id = db.insert_scope_version(
        settings.db_path,
        project_id=project_id,
        meeting_id=meeting_id,
        version_number=next_ver,
        is_followup=True,
        scope=updated_scope,
        tasks=tasks,
        proposal=prop_res.data,
        followup_diff=followup_diff,
        total_hours_min=h_min,
        total_hours_max=h_max,
        total_hours_likely=h_likely,
        estimated_cost_usd=est_cost_usd,
        llm_cost_usd=round(llm_cost, 8),
        latency_ms=total_latency,
        model_used=model_used,
    )

    return {
        "project_id": project_id,
        "meeting_id": meeting_id,
        "scope_version": db.get_scope_version(settings.db_path, scope_id),
    }
