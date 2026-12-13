"""Automated tests for Task 1 (Knowledge Brain).

Uses an isolated temporary SQLite database and a deterministic mock LLM client
so tests run fast, offline, and without spending API quota.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app import db, ingest
from app.config import Settings
from app.llm import LLMResult
from app.main import create_app


class FakeLLMClient:
    """Deterministic stub replacing RateLimitedLLMClient during offline unit tests."""

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
    ) -> LLMResult:
        return LLMResult(
            data={
                "answer": "Based on the knowledge base, SSO can be enabled in Admin > Security.",
                "confidence": 0.92,
                "needs_human": False,
                "reason": "Direct match in context.",
            },
            model_used=model_override or "fake-gemini-flash",
            provider="mock",
            prompt_tokens=120,
            completion_tokens=25,
            estimated_cost_usd=0.000033,
            latency_ms=4.2,
        )

    async def describe_image_url(self, image_url: str, page_title: str = "") -> str:
        return ""


def _make_test_app(tmp_path: Path) -> TestClient:
    settings = Settings(
        port=8001,
        db_path=tmp_path / "test_task1.db",
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        openrouter_api_key="",
        openrouter_model="meta-llama/llama-3.3-70b-instruct:free",
        default_sitemap_url="https://example.com/sitemap.xml",
        crawl_delay_seconds=0.0,
        max_ingest_pages=10,
        max_images_per_page=1,
        confidence_threshold=0.55,
        llm_min_delay_seconds=0.0,
        llm_max_retries=1,
        llm_timeout_seconds=10.0,
    )
    app = create_app(settings)
    app.state.llm_client = FakeLLMClient()
    return TestClient(app)


def test_health_and_validation(tmp_path: Path) -> None:
    client = _make_test_app(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "task1-knowledge-brain"

    # Blank question should be rejected cleanly with 422
    bad = client.post("/ask", json={"question": "   "})
    assert bad.status_code == 422


def test_unknown_question_creates_human_task_and_learn_resolves_it(
    tmp_path: Path,
) -> None:
    client = _make_test_app(tmp_path)

    # 1. Ask an unknown question -> needs_human=True + creates task
    ask1 = client.post("/ask", json={"question": "How do I enable SAML SSO?"})
    assert ask1.status_code == 200
    d1 = ask1.json()
    assert d1["needs_human"] is True
    task_id = d1["human_task_id"]
    assert isinstance(task_id, int)

    open_tasks = client.get("/human-tasks?status=open").json()
    assert open_tasks["count"] == 1

    # 2. Expert teaches Task 1 via /learn -> resolves human task
    learn_resp = client.post(
        "/learn",
        json={
            "question": "How do I enable SAML SSO?",
            "answer": "Go to Admin > Security > SAML SSO and upload your IdP XML.",
            "tags": ["sso", "security"],
            "human_task_id": task_id,
        },
    )
    assert learn_resp.status_code == 200
    assert learn_resp.json()["resolved_human_task_id"] == task_id

    open_after = client.get("/human-tasks?status=open").json()
    assert open_after["count"] == 0

    # 3. Re-asking finds the learned Q&A and answers confidently
    ask2 = client.post("/ask", json={"question": "How do I enable SAML SSO?"})
    assert ask2.status_code == 200
    d2 = ask2.json()
    assert d2["needs_human"] is False
    assert d2["confidence"] >= 0.8
    assert any(s["type"] == "learned_qa" for s in d2["sources"])


def test_manual_ingest_diff_and_sitemap_xml_parser(tmp_path: Path) -> None:
    client = _make_test_app(tmp_path)

    r1 = client.post(
        "/ingest/manual",
        json={
            "url": "https://example.com/pricing",
            "title": "Pricing Plans",
            "content": "Starter plan is $29/month. Pro plan includes SSO.",
            "image_notes": "Image alt: Pricing comparison table",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["change"] == "added"

    # Same content -> unchanged
    r2 = client.post(
        "/ingest/manual",
        json={
            "url": "https://example.com/pricing",
            "title": "Pricing Plans",
            "content": "Starter plan is $29/month. Pro plan includes SSO.",
            "image_notes": "Image alt: Pricing comparison table",
        },
    )
    assert r2.json()["change"] == "unchanged"

    # Updated content -> updated
    r3 = client.post(
        "/ingest/manual",
        json={
            "url": "https://example.com/pricing",
            "title": "Pricing Plans",
            "content": "Starter plan is $39/month. Pro plan includes SAML SSO.",
            "image_notes": "Image alt: Pricing comparison table",
        },
    )
    assert r3.json()["change"] == "updated"

    # Verify XML sitemap parser handles both urlset & sitemapindex
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://example.com/a</loc><lastmod>2026-01-01</lastmod></url>
      <url><loc>https://example.com/b</loc></url>
    </urlset>"""
    children, urls = ingest.parse_sitemap_xml(xml)
    assert children == []
    assert [u["url"] for u in urls] == ["https://example.com/a", "https://example.com/b"]

    # Verify removed-page diff detection
    db_path = tmp_path / "test_task1.db"
    db.upsert_page(
        db_path,
        url="https://example.com/old-page",
        sitemap_url="https://example.com/sitemap.xml",
        title="Old",
        meta_description="",
        content="Old page",
        image_notes="",
        content_hash="abc",
    )
    removed = db.mark_removed_pages(
        db_path, "https://example.com/sitemap.xml", {"https://example.com/a"}
    )
    assert removed == ["https://example.com/old-page"]
