"""Automated tests for Task 3 (Meeting-to-Scope).

Uses an isolated temp SQLite DB, mock LLM, and mock Task 1 HTTP client
so tests run fast and offline without spending free-tier quota.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings, TASK3_DIR
from app.llm import LLMResult
from app.main import create_app
from app.pipeline import chunk_transcript


class MockLLMClient:
    """Deterministic multi-stage LLM stub for offline testing."""

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_override: str | None = None,
    ) -> LLMResult:
        if "Scoping Analyst" in system_prompt:
            data: dict[str, Any] = {
                "project_summary": "Launch a solar contractor directory.",
                "requirements": [
                    {
                        "name": "Custom Domain & SSL",
                        "description": "Connect custom domain and enable SSL.",
                        "knowledge_query": "How to connect a live domain name and SSL?",
                        "explicitly_out_of_scope": False,
                    },
                    {
                        "name": "Custom HubSpot Webhook",
                        "description": "Push Gold leads into HubSpot with custom region tags.",
                        "knowledge_query": "Does built-in support custom HubSpot region webhook?",
                        "explicitly_out_of_scope": False,
                    },
                ],
                "constraints": ["Launch in 4 weeks"],
                "open_questions": ["Confirm HubSpot API tier"],
            }
        elif "Technical Lead & Estimator" in system_prompt:
            data = {
                "tasks": [
                    {
                        "task_name": "Configure domain & SSL",
                        "requirement_name": "Custom Domain & SSL",
                        "fit_type": "built_in_setting",
                        "role": "Consultant",
                        "hours_min": 1,
                        "hours_likely": 2,
                        "hours_max": 3,
                        "assumptions": "DNS access available",
                        "risks": "Propagation delay",
                    },
                    {
                        "task_name": "Build HubSpot webhook relay",
                        "requirement_name": "Custom HubSpot Webhook",
                        "fit_type": "custom_code",
                        "role": "Backend Dev",
                        "hours_min": 8,
                        "hours_likely": 12,
                        "hours_max": 16,
                        "assumptions": "HubSpot private app token provided",
                        "risks": "API rate limits",
                    },
                ],
                "out_of_scope_assumptions": ["Native mobile app excluded"],
            }
        elif "Follow-Up Change Detector" in system_prompt:
            data = {
                "summary": "Expanded HubSpot mapping, added SMTP setup, flagged mobile app as extra.",
                "changed_existing": [
                    {
                        "item": "Custom HubSpot Webhook",
                        "previous_spec": "Gold leads with region tag",
                        "new_spec": "Silver + Gold leads with 12 deal properties",
                        "delta_hours": 6,
                        "fit_type": "custom_code",
                    }
                ],
                "newly_added": [
                    {
                        "item": "SendGrid SMTP Setup",
                        "description": "Configure SMTP email sending",
                        "fit_type": "built_in_setting",
                        "estimated_hours": 2,
                        "reason": "Standard onboarding email configuration",
                    }
                ],
                "out_of_scope_extra": [
                    {
                        "item": "React Native Mobile App",
                        "why_extra": "Explicitly excluded from web directory agreement",
                        "extra_hours": 80,
                        "fit_type": "custom_code",
                    }
                ],
            }
        else:
            data = {
                "executive_summary": "Structured proposal for CleanEnergy Alliance.",
                "deliverables": ["Configured directory", "HubSpot webhook"],
                "timeline_weeks": "2-3 weeks",
                "investment_summary": "14 likely hours ($1,750)",
                "out_of_scope_exclusions": ["Mobile app"],
                "next_steps": ["Human review & approval", "Kickoff"],
                "markdown_proposal": "# Proposal\nReady upon approval.",
            }

        return LLMResult(
            data=data,
            model_used=model_override or "mock-gemini",
            provider="mock",
            prompt_tokens=150,
            completion_tokens=60,
            estimated_cost_usd=0.00004,
            latency_ms=3.0,
        )


class MockTask1Client:
    """Simulates Task 1 HTTP answers: domain is built-in, HubSpot webhook is custom."""

    async def health(self) -> dict[str, Any]:
        return {"reachable": True}

    async def ask(
        self, question: str, model_override: str | None = None
    ) -> dict[str, Any]:
        q_low = question.lower()
        if "domain" in q_low or "smtp" in q_low:
            return {
                "question": question,
                "answer": "Domain & SSL setup is built into Settings > Domain Manager.",
                "sources": [{"type": "page", "id": "1", "title": "Domain Guide", "url": "https://support.brilliantdirectories.com/domain"}],
                "confidence": 0.9,
                "needs_human": False,
                "estimated_cost_usd": 0.00001,
            }
        return {
            "question": question,
            "answer": "Not found in product documentation.",
            "sources": [],
            "confidence": 0.2,
            "needs_human": True,
            "estimated_cost_usd": 0.00001,
        }


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        port=8003,
        db_path=tmp_path / "test_task3.db",
        task1_url="http://localhost:8001",
        gemini_api_key="test-key",
        gemini_model="gemini-3.5-flash-lite",
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        openrouter_api_key="",
        openrouter_model="meta-llama/llama-3.3-70b-instruct:free",
        hourly_rate_usd=125.0,
        max_task1_checks_per_meeting=10,
        transcript_chunk_chars=6000,
        llm_min_delay_seconds=0.0,
        llm_max_retries=1,
        llm_timeout_seconds=10.0,
    )
    app = create_app(
        settings_override=settings,
        llm_override=MockLLMClient(),
        task1_override=MockTask1Client(),
    )
    return TestClient(app)


def test_sample_transcripts_and_chunking() -> None:
    t_dir = Path(TASK3_DIR) / "data" / "transcripts"
    files = sorted(t_dir.glob("*.txt"))
    assert len(files) >= 3

    long_text = ("Line of meeting transcript.\n" * 400).strip()
    chunks = chunk_transcript(long_text, chunk_chars=1500, overlap=150)
    assert len(chunks) > 1


def test_scope_approval_gate_and_followup_change_detector(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Blank transcript should fail validation cleanly
    bad = client.post(
        "/meetings/scope",
        json={
            "client_name": "Acme",
            "project_name": "Demo",
            "transcript": "   ",
        },
    )
    assert bad.status_code == 422

    # 1. Initial scope -> starts pending_approval; Task 1 tags domain as built_in_setting
    init_res = client.post(
        "/meetings/scope",
        json={
            "client_name": "CleanEnergy Alliance",
            "project_name": "Solar Directory",
            "transcript": "We need a custom domain with SSL and a custom HubSpot CRM webhook.",
        },
    )
    assert init_res.status_code == 200
    body = init_res.json()
    project_id = body["project_id"]
    sv1 = body["scope_version"]
    assert sv1["approval_status"] == "pending_approval"
    assert sv1["client_ready"] is False
    fit_map = {item["name"]: item["fit_type"] for item in sv1["scope"]["in_scope_items"]}
    assert fit_map["Custom Domain & SSL"] == "built_in_setting"
    assert fit_map["Custom HubSpot Webhook"] == "custom_code"

    # 2. Export must be blocked (409) before human approval!
    blocked_export = client.get(f"/scopes/{sv1['id']}/export")
    assert blocked_export.status_code == 409

    # 3. Approve scope -> export succeeds
    approve_res = client.post(
        f"/scopes/{sv1['id']}/approve",
        json={
            "decision": "approved",
            "reviewer_name": "Alex Rivera",
            "notes": "Verified Task 1 settings vs custom work.",
        },
    )
    assert approve_res.status_code == 200
    assert approve_res.json()["scope_version"]["client_ready"] is True

    export_res = client.get(f"/scopes/{sv1['id']}/export")
    assert export_res.status_code == 200
    assert export_res.json()["approved_by"] == "Alex Rivera"

    # 4. Follow-up meeting -> separates changed_existing, newly_added, out_of_scope_extra
    fu_res = client.post(
        f"/projects/{project_id}/followup",
        json={
            "meeting_title": "Follow-up Review",
            "transcript": "Expand HubSpot to 12 fields, add SendGrid SMTP, and quote React Native mobile app separately.",
        },
    )
    assert fu_res.status_code == 200
    sv2 = fu_res.json()["scope_version"]
    assert sv2["version_number"] == 2
    assert sv2["is_followup"] is True
    assert sv2["approval_status"] == "pending_approval"
    diff = sv2["followup_diff"]
    assert len(diff["changed_existing"]) == 1
    assert len(diff["newly_added"]) == 1
    assert diff["newly_added"][0]["fit_type"] == "built_in_setting"
    assert len(diff["out_of_scope_extra"]) == 1
    assert diff["out_of_scope_extra"][0]["extra_cost_usd"] == 10000.0
