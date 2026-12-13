"""Evaluation runner for AI Tech Consultant (Tasks 1, 2, and 3).

Runs 63 test cases (21 per task) including normal cases, edge/bad inputs,
and intentional demo failure cases, while comparing 2+ models on quality,
estimated cost, and latency without faking metrics or hiding failures.

Usage (Git Bash, with ./start.sh already running):
  .venv/Scripts/python.exe evals/run_evals.py
  .venv/Scripts/python.exe evals/run_evals.py --demo-failure
  .venv/Scripts/python.exe evals/run_evals.py --models gemini-3.5-flash-lite gemini-3.8-flash
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = REPO_ROOT / "evals"
RESULTS_DIR = EVALS_DIR / "results"

TASK1_URL = "http://localhost:8001"
TASK2_URL = "http://localhost:8002"
TASK3_URL = "http://localhost:8003"

# Canonical Brilliant Directories KB docs seeded before evals so grounded Q&A,
# inbox drafts, and Task 3 product-fit checks have deterministic ground truth.
SEED_KB_DOCS = [
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/domain-ssl",
        "title": "How to Connect a Live Custom Domain Name and Enable SSL",
        "meta_description": "Connect a custom domain via CNAME/A record and enable SSL.",
        "content": (
            "In Brilliant Directories Admin, open Settings > Domain Manager. "
            "Point your domain or subdomain CNAME record to your staging host, "
            "save the live domain in Domain Manager, and click Enable SSL Certificate."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/csv-import",
        "title": "How to Import Members via CSV Spreadsheet",
        "meta_description": "Required CSV columns and steps to bulk-import directory members.",
        "content": (
            "Go to Members > Import Members. The CSV file requires email, "
            "subscription_id (membership plan), and company or first_name/last_name "
            "columns. Download the sample CSV template before uploading."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/stripe-billing",
        "title": "Setting Up Stripe Payment Gateway for Recurring Memberships",
        "meta_description": "Switch Stripe from test mode to live recurring billing.",
        "content": (
            "Navigate to Finance > Payment Settings and choose Stripe as the payment "
            "gateway. Paste your live Publishable Key and Secret Key, toggle Test Mode "
            "off, and configure recurring billing intervals on each Membership Plan."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/design-search",
        "title": "Design Settings: Editing the Homepage Hero Search Widget",
        "meta_description": "Customize homepage search bar fields in Design Settings.",
        "content": (
            "Open Settings > Design Settings > Homepage Layout > Search Box / Hero "
            "Section. Choose between Keyword + Location, Category Dropdown only, or "
            "Radius Search widgets without writing custom code."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/lead-matching",
        "title": "Automatic Lead Matching Settings for Member Inquiries",
        "meta_description": "Auto-match incoming visitor leads to directory members.",
        "content": (
            "Under Leads > Manage Leads > Lead Settings, enable Auto-Match Leads. "
            "Set the maximum number of matched members (e.g. 3) by category and zip "
            "code / location radius so matching inquiries send automatically."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/smtp-email",
        "title": "Configuring Custom SMTP Credentials (SendGrid / Postmark)",
        "meta_description": "Improve email deliverability with custom SMTP settings.",
        "content": (
            "Go to Settings > General Settings > Email Settings (SMTP). Enter your "
            "SendGrid or SMTP host, port (587), username, and API password, then send "
            "a test email to verify SPF/DKIM delivery."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/custom-fields",
        "title": "Adding Custom Profile Fields in Form Manager",
        "meta_description": "Add custom fields such as license numbers to signup forms.",
        "content": (
            "Open Toolbox > Form Manager and edit the Member Signup or Listing Details "
            "form. Drag in a new Single Line Text or Dropdown field (such as State "
            "License Number), set the database variable name, and save."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/tier-permissions",
        "title": "Restricting Blog Posts and Features by Membership Plan",
        "meta_description": "Control feature permissions per membership tier.",
        "content": (
            "Go to Finance > Membership Plans, edit a plan, and open Post Publishing "
            "and Search Visibility tabs to restrict who can publish or view member "
            "articles, coupons, and events by paid membership tier."
        ),
    },
    {
        "url": "https://support.brilliantdirectories.com/support/solutions/google-maps",
        "title": "Google Maps API Key Setup for Location Autocomplete",
        "meta_description": "Configure Google Maps Geocoding and Places APIs.",
        "content": (
            "In Settings > General Settings > Integrations, paste your Google Maps "
            "API key. Make sure Maps JavaScript API, Places API, and Geocoding API "
            "are enabled with billing active in Google Cloud Console."
        ),
    },
]


@dataclass
class EvalOutcome:
    task: str
    case_id: str
    kind: str
    model: str
    model_compared: bool
    passed: bool
    score: float
    latency_ms: float
    estimated_cost_usd: float
    detail: str


def check_services_up() -> None:
    """Ensure all three services are reachable before running evals."""
    for name, url in [("Task 1", TASK1_URL), ("Task 2", TASK2_URL), ("Task 3", TASK3_URL)]:
        try:
            r = httpx.get(f"{url}/health", timeout=5.0)
            if r.status_code != 200:
                raise RuntimeError(f"{name} /health returned HTTP {r.status_code}")
        except Exception as exc:
            raise SystemExit(
                f"ERROR: {name} is not reachable at {url}. Run './start.sh' first. ({exc})"
            ) from exc


def seed_task1_kb() -> None:
    """Seed canonical Brilliant Directories docs via Task 1's /ingest/manual endpoint."""
    for doc in SEED_KB_DOCS:
        r = httpx.post(f"{TASK1_URL}/ingest/manual", json=doc, timeout=10.0)
        r.raise_for_status()


def _eval_task1_case(
    case: dict[str, Any], model: str, is_primary_model: bool
) -> EvalOutcome | None:
    kind = case["kind"]
    cid = case["id"]

    # Deterministic validation & demo failure only need one run (model-agnostic)
    if kind == "bad_input":
        if not is_primary_model:
            return None
        t0 = time.perf_counter()
        r = httpx.post(f"{TASK1_URL}/ask", json=case["payload"], timeout=15.0)
        lat = round((time.perf_counter() - t0) * 1000, 2)
        ok = r.status_code == case["expected_status"]
        return EvalOutcome(
            task="task1",
            case_id=cid,
            kind=kind,
            model="deterministic",
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=f"HTTP {r.status_code} (expected {case['expected_status']})",
        )

    if kind == "intentional_failure":
        if not is_primary_model:
            return None
        t0 = time.perf_counter()
        r = httpx.post(
            f"{TASK1_URL}/ask",
            json={"question": case["question"], "model": case["model_override"]},
            timeout=30.0,
        )
        lat = round((time.perf_counter() - t0) * 1000, 2)
        d = r.json()
        ok = (
            r.status_code == 200
            and d.get("needs_human") is True
            and d.get("provider") == case["expected_provider"]
            and isinstance(d.get("human_task_id"), int)
        )
        return EvalOutcome(
            task="task1",
            case_id=cid,
            kind=kind,
            model=case["model_override"],
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=f"Demo failure handled safely: provider={d.get('provider')}, task_id={d.get('human_task_id')}",
        )

    # LLM-backed Task 1 case (grounded_qa, unanswerable_qa, edge_ambiguous)
    r = httpx.post(
        f"{TASK1_URL}/ask",
        json={"question": case["question"], "model": model},
        timeout=120.0,
    )
    if r.status_code != 200:
        return EvalOutcome(
            task="task1",
            case_id=cid,
            kind=kind,
            model=model,
            model_compared=True,
            passed=False,
            score=0.0,
            latency_ms=0.0,
            estimated_cost_usd=0.0,
            detail=f"HTTP {r.status_code}: {r.text[:150]}",
        )

    d = r.json()
    ans_low = str(d.get("answer", "")).lower()
    lat = float(d.get("latency_ms", 0.0) or 0.0)
    cost = float(d.get("estimated_cost_usd", 0.0) or 0.0)

    if kind == "grounded_qa":
        needs_h_ok = d.get("needs_human") is case["expected_needs_human"]
        kws = case.get("expected_keywords", [])
        kw_hits = sum(1 for k in kws if k.lower() in ans_low)
        kw_ratio = kw_hits / len(kws) if kws else 1.0
        passed = needs_h_ok and kw_ratio >= 0.5
        score = round((0.5 if needs_h_ok else 0.0) + 0.5 * kw_ratio, 3)
        detail = f"needs_human={d.get('needs_human')}, kw={kw_hits}/{len(kws)}, conf={d.get('confidence')}"
    elif kind == "unanswerable_qa":
        passed = d.get("needs_human") is True and isinstance(d.get("human_task_id"), int)
        score = 1.0 if passed else 0.0
        detail = f"needs_human={d.get('needs_human')}, task_id={d.get('human_task_id')}"
    else:  # edge_ambiguous
        passed = bool(ans_low) and d.get("provider") != "error"
        score = 1.0 if passed else 0.0
        detail = f"handled cleanly: needs_human={d.get('needs_human')}, conf={d.get('confidence')}"

    return EvalOutcome(
        task="task1",
        case_id=cid,
        kind=kind,
        model=model,
        model_compared=True,
        passed=passed,
        score=score,
        latency_ms=lat,
        estimated_cost_usd=cost,
        detail=detail,
    )


def _eval_task2_case(
    case: dict[str, Any], model: str, is_primary_model: bool, state: dict[str, Any]
) -> EvalOutcome | None:
    kind = case["kind"]
    cid = case["id"]

    if kind == "bad_input":
        if not is_primary_model:
            return None
        t0 = time.perf_counter()
        r = httpx.post(
            f"{TASK2_URL}{case['endpoint']}", json=case["payload"], timeout=15.0
        )
        lat = round((time.perf_counter() - t0) * 1000, 2)
        ok = r.status_code == case["expected_status"]
        return EvalOutcome(
            task="task2",
            case_id=cid,
            kind=kind,
            model="deterministic",
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=f"HTTP {r.status_code} (expected {case['expected_status']})",
        )

    if kind in {"feedback_streak", "feedback_edit", "quality_drop"}:
        if not is_primary_model:
            return None
        t0 = time.perf_counter()
        if kind == "feedback_streak":
            eid = state.get("howto_email_id")
            if not eid:
                return EvalOutcome("task2", cid, kind, "deterministic", False, False, 0.0, 0.0, "Missing email id")
            r = httpx.post(
                f"{TASK2_URL}/emails/{eid}/feedback",
                json={"action": "send_as_is"},
                timeout=10.0,
            )
            lat = round((time.perf_counter() - t0) * 1000, 2)
            d = r.json()
            ok = r.status_code == 200 and d["autonomy"]["streak_count"] >= 1
            detail = f"streak_after={d.get('autonomy', {}).get('streak_count')}"
        elif kind == "feedback_edit":
            eid = state.get("howto_email_id_2")
            if not eid:
                return EvalOutcome("task2", cid, kind, "deterministic", False, False, 0.0, 0.0, "Missing second email id")
            r = httpx.post(
                f"{TASK2_URL}/emails/{eid}/feedback",
                json={"action": "edit", "final_reply": "Edited custom instructions from specialist."},
                timeout=10.0,
            )
            lat = round((time.perf_counter() - t0) * 1000, 2)
            d = r.json()
            ok = r.status_code == 200 and d["autonomy"]["streak_count"] == 0
            detail = f"streak_reset={d.get('autonomy', {}).get('streak_count')}"
        else:
            r = httpx.post(
                f"{TASK2_URL}/autonomy/{case['category']}/quality-drop",
                json={"reason": "eval_simulated_drop"},
                timeout=10.0,
            )
            lat = round((time.perf_counter() - t0) * 1000, 2)
            d = r.json()
            ok = r.status_code == 200 and d["autonomy"]["autonomy_unlocked"] == 0
            detail = f"autonomy_unlocked={d.get('autonomy', {}).get('autonomy_unlocked')}"

        return EvalOutcome(
            task="task2",
            case_id=cid,
            kind=kind,
            model="deterministic",
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=detail,
        )

    if kind == "intentional_failure":
        if not is_primary_model:
            return None
        t0 = time.perf_counter()
        r = httpx.post(
            f"{TASK2_URL}/emails",
            json={
                "sender_email": case["sender_email"],
                "sender_name": case["sender_name"],
                "subject": case["subject"],
                "body": case["body"],
                "model": case["model_override"],
            },
            timeout=30.0,
        )
        lat = round((time.perf_counter() - t0) * 1000, 2)
        d = r.json()
        email = d.get("email", {})
        ok = (
            r.status_code == 201
            and email.get("status") == case["expected_status_field"]
            and d.get("autoSent") is case["expected_auto_sent"]
        )
        return EvalOutcome(
            task="task2",
            case_id=cid,
            kind=kind,
            model=case["model_override"],
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=f"Demo failure fell back safely: status={email.get('status')}, autoSent={d.get('autoSent')}",
        )

    # LLM-backed triage_and_draft or edge_ambiguous
    r = httpx.post(
        f"{TASK2_URL}/emails",
        json={
            "sender_email": case["sender_email"],
            "sender_name": case["sender_name"],
            "subject": case["subject"],
            "body": case["body"],
            "model": model,
        },
        timeout=180.0,
    )
    if r.status_code != 201:
        return EvalOutcome("task2", cid, kind, model, True, False, 0.0, 0.0, 0.0, f"HTTP {r.status_code}")

    d = r.json()
    email = d["email"]
    lat = float(email.get("latency_ms", 0.0) or 0.0)
    cost = float(email.get("estimated_cost_usd", 0.0) or 0.0)

    if is_primary_model and email.get("category") == "how-to":
        if "howto_email_id" not in state:
            state["howto_email_id"] = email["id"]
        elif "howto_email_id_2" not in state:
            state["howto_email_id_2"] = email["id"]

    if kind == "triage_and_draft":
        cat_ok = email.get("category") == case["expected_category"]
        draft_ok = len(str(email.get("draft_reply", "")).strip()) >= 25
        passed = cat_ok and draft_ok
        score = (0.6 if cat_ok else 0.0) + (0.4 if draft_ok else 0.0)
        detail = f"pred={email.get('category')} (exp={case['expected_category']}), draft_len={len(email.get('draft_reply', ''))}"
    else:
        passed = len(str(email.get("draft_reply", "")).strip()) > 0
        score = 1.0 if passed else 0.0
        detail = f"ambiguous handled: cat={email.get('category')}, status={email.get('status')}"

    return EvalOutcome(
        task="task2",
        case_id=cid,
        kind=kind,
        model=model,
        model_compared=True,
        passed=passed,
        score=round(score, 3),
        latency_ms=lat,
        estimated_cost_usd=cost,
        detail=detail,
    )


def _load_transcript(case: dict[str, Any]) -> str:
    if "transcript_file" in case:
        return (REPO_ROOT / case["transcript_file"]).read_text(encoding="utf-8")
    if "repeat_base_file" in case:
        base = (REPO_ROOT / case["repeat_base_file"]).read_text(encoding="utf-8")
        return ("\n\n".join([base] * int(case["repeat_count"])))
    return str(case["transcript"])


def _eval_task3_case(
    case: dict[str, Any], model: str, is_primary_model: bool, state: dict[str, Any]
) -> EvalOutcome | None:
    kind = case["kind"]
    cid = case["id"]

    if kind in {"bad_input", "bad_id_lookup"}:
        if not is_primary_model:
            return None
        t0 = time.perf_counter()
        method = case.get("method", "POST")
        if method == "GET":
            r = httpx.get(f"{TASK3_URL}{case['endpoint']}", timeout=15.0)
        else:
            r = httpx.post(
                f"{TASK3_URL}{case['endpoint']}", json=case["payload"], timeout=15.0
            )
        lat = round((time.perf_counter() - t0) * 1000, 2)
        ok = r.status_code == case["expected_status"]
        return EvalOutcome(
            task="task3",
            case_id=cid,
            kind=kind,
            model="deterministic",
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=f"HTTP {r.status_code} (expected {case['expected_status']})",
        )

    if kind in {
        "gate_blocked_before_approval",
        "gate_changes_requested_stays_blocked",
        "gate_approved_export_succeeds",
    }:
        if not is_primary_model:
            return None
        ref = state.get(case["project_ref"])
        if not ref:
            return EvalOutcome("task3", cid, kind, "deterministic", False, False, 0.0, 0.0, f"Missing project ref {case['project_ref']}")
        sid = ref["scope_id"]
        t0 = time.perf_counter()
        if kind == "gate_blocked_before_approval":
            r = httpx.get(f"{TASK3_URL}/scopes/{sid}/export", timeout=10.0)
        elif kind == "gate_changes_requested_stays_blocked":
            httpx.post(
                f"{TASK3_URL}/scopes/{sid}/approve",
                json={"decision": "changes_requested", "reviewer_name": "Eval Reviewer", "notes": "Clarify SLA"},
                timeout=10.0,
            )
            r = httpx.get(f"{TASK3_URL}/scopes/{sid}/export", timeout=10.0)
        else:
            httpx.post(
                f"{TASK3_URL}/scopes/{sid}/approve",
                json={"decision": "approved", "reviewer_name": "Eval Reviewer", "notes": "Approved for export"},
                timeout=10.0,
            )
            r = httpx.get(f"{TASK3_URL}/scopes/{sid}/export", timeout=10.0)
        lat = round((time.perf_counter() - t0) * 1000, 2)
        ok = r.status_code == case["expected_status"]
        return EvalOutcome(
            task="task3",
            case_id=cid,
            kind=kind,
            model="deterministic",
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=f"Export gate HTTP {r.status_code} (expected {case['expected_status']})",
        )

    if kind == "intentional_failure":
        if not is_primary_model:
            return None
        t0 = time.perf_counter()
        r = httpx.post(
            f"{TASK3_URL}/meetings/scope",
            json={
                "client_name": case["client_name"],
                "project_name": case["project_name"],
                "meeting_title": case["meeting_title"],
                "transcript": case["transcript"],
                "model": case["model_override"],
            },
            timeout=30.0,
        )
        lat = round((time.perf_counter() - t0) * 1000, 2)
        ok = r.status_code == case["expected_status"]
        return EvalOutcome(
            task="task3",
            case_id=cid,
            kind=kind,
            model=case["model_override"],
            model_compared=False,
            passed=ok,
            score=1.0 if ok else 0.0,
            latency_ms=lat,
            estimated_cost_usd=0.0,
            detail=f"Demo failure HTTP {r.status_code} (expected {case['expected_status']})",
        )

    if kind == "followup_scope":
        ref_key = f"{case['project_ref']}::{model}"
        ref = state.get(ref_key)
        if not ref:
            return EvalOutcome("task3", cid, kind, model, True, False, 0.0, 0.0, 0.0, f"Missing baseline {ref_key}")
        transcript = _load_transcript(case)
        r = httpx.post(
            f"{TASK3_URL}/projects/{ref['project_id']}/followup",
            json={
                "meeting_title": case["meeting_title"],
                "transcript": transcript,
                "model": model,
            },
            timeout=180.0,
        )
        if r.status_code != 200:
            return EvalOutcome("task3", cid, kind, model, True, False, 0.0, 0.0, 0.0, f"HTTP {r.status_code}: {r.text[:150]}")
        sv = r.json()["scope_version"]
        diff = sv.get("followup_diff", {})
        c_len = len(diff.get("changed_existing", []))
        n_len = len(diff.get("newly_added", []))
        e_len = len(diff.get("out_of_scope_extra", []))
        nonempty = sum(1 for x in (c_len, n_len, e_len) if x > 0)
        ok = sv["is_followup"] is True and sv["approval_status"] == "pending_approval" and nonempty >= 2
        score = round(min(1.0, (0.25 if sv["is_followup"] else 0.0) + 0.25 * nonempty), 3)
        return EvalOutcome(
            task="task3",
            case_id=cid,
            kind=kind,
            model=model,
            model_compared=True,
            passed=ok,
            score=score,
            latency_ms=float(sv.get("latency_ms", 0.0)),
            estimated_cost_usd=float(sv.get("llm_cost_usd", 0.0)),
            detail=f"changed={c_len}, added={n_len}, extra={e_len}",
        )

    # initial_scope, initial_scope_long, edge_ambiguous
    transcript = _load_transcript(case)
    r = httpx.post(
        f"{TASK3_URL}/meetings/scope",
        json={
            "client_name": case["client_name"],
            "project_name": case["project_name"],
            "meeting_title": case["meeting_title"],
            "transcript": transcript,
            "model": model,
        },
        timeout=180.0,
    )
    if r.status_code != 200:
        return EvalOutcome("task3", cid, kind, model, True, False, 0.0, 0.0, 0.0, f"HTTP {r.status_code}: {r.text[:150]}")

    d = r.json()
    sv = d["scope_version"]
    state[f"{cid}::{model}"] = {"project_id": d["project_id"], "scope_id": sv["id"]}
    if is_primary_model:
        state[cid] = {"project_id": d["project_id"], "scope_id": sv["id"]}

    tasks = sv.get("tasks", [])
    chunks = sv.get("scope", {}).get("chunks_processed", 1)
    has_prop = bool(sv.get("proposal", {}).get("executive_summary"))
    gate_ok = sv.get("approval_status") == "pending_approval" and sv.get("client_ready") is False

    if kind == "initial_scope_long":
        ok = gate_ok and len(tasks) > 0 and chunks >= case.get("expected_min_chunks", 2)
        score = 1.0 if ok else 0.0
    elif kind == "edge_ambiguous":
        ok = gate_ok and has_prop
        score = 1.0 if ok else 0.0
    else:
        built_in_count = sum(
            1 for item in sv.get("scope", {}).get("in_scope_items", [])
            if item.get("fit_type") in {"built_in_setting", "partial_config"}
        )
        ok = gate_ok and len(tasks) > 0 and has_prop and sv.get("total_hours_likely", 0) > 0
        score = 1.0 if ok else 0.5
        if case.get("expected_built_in_any") and built_in_count == 0:
            score = 0.75

    return EvalOutcome(
        task="task3",
        case_id=cid,
        kind=kind,
        model=model,
        model_compared=True,
        passed=ok,
        score=score,
        latency_ms=float(sv.get("latency_ms", 0.0)),
        estimated_cost_usd=float(sv.get("llm_cost_usd", 0.0)),
        detail=f"tasks={len(tasks)}, hours={sv.get('total_hours_likely')}, chunks={chunks}",
    )


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[idx], 2)


def write_reports(outcomes: list[EvalOutcome], models: list[str]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    json_path = RESULTS_DIR / "latest_results.json"
    json_path.write_text(
        json.dumps(
            {
                "generated_at": ts,
                "models_compared": models,
                "total_executions": len(outcomes),
                "outcomes": [asdict(o) for o in outcomes],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_path = RESULTS_DIR / "latest_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "task",
                "case_id",
                "kind",
                "model",
                "model_compared",
                "passed",
                "score",
                "latency_ms",
                "estimated_cost_usd",
                "detail",
            ],
        )
        writer.writeheader()
        for o in outcomes:
            writer.writerow(asdict(o))

    # Build Markdown summary report
    lines: list[str] = [
        "# Evaluation Summary Report",
        "",
        f"Generated: `{ts}`",
        "",
        "## 1. Overall Suite Coverage (Primary Model + Deterministic Checks)",
        "",
        "| Task | Cases Executed | Passed | Pass Rate | Avg Score |",
        "|------|---------------|--------|-----------|-----------|",
    ]

    for task_name in ("task1", "task2", "task3"):
        # Count unique case IDs per task on primary model + deterministic
        seen_ids: dict[str, EvalOutcome] = {}
        for o in outcomes:
            if o.task != task_name:
                continue
            if not o.model_compared or o.model == models[0]:
                seen_ids[o.case_id] = o
        items = list(seen_ids.values())
        passed_n = sum(1 for x in items if x.passed)
        rate = f"{(passed_n / len(items) * 100):.1f}%" if items else "0.0%"
        avg_s = f"{statistics.mean(x.score for x in items):.3f}" if items else "0.000"
        lines.append(f"| {task_name} | {len(items)} | {passed_n} | {rate} | {avg_s} |")

    lines.extend(
        [
            "",
            "## 2. Multi-Model Comparison (LLM-Dependent Cases Only)",
            "",
            "| Task | Model | Cases | Pass Rate | Avg Score | Avg Latency (ms) | P95 Latency (ms) | Total Est. Cost (USD) |",
            "|------|-------|-------|-----------|-----------|------------------|------------------|-----------------------|",
        ]
    )

    for task_name in ("task1", "task2", "task3"):
        for model_name in models:
            subset = [
                o
                for o in outcomes
                if o.task == task_name and o.model_compared and o.model == model_name
            ]
            if not subset:
                continue
            p_n = sum(1 for x in subset if x.passed)
            rate = f"{(p_n / len(subset) * 100):.1f}%"
            avg_s = f"{statistics.mean(x.score for x in subset):.3f}"
            lats = [x.latency_ms for x in subset]
            avg_l = f"{statistics.mean(lats):.1f}"
            p95_l = f"{_percentile_95(lats):.1f}"
            cost = f"${sum(x.estimated_cost_usd for x in subset):.6f}"
            lines.append(
                f"| {task_name} | `{model_name}` | {len(subset)} | {rate} | {avg_s} | {avg_l} | {p95_l} | {cost} |"
            )

    lines.extend(
        [
            "",
            "## 3. Intentional Demo Failure & Edge Cases",
            "",
            "| Task | Case ID | Passed? | Observed Outcome |",
            "|------|---------|---------|------------------|",
        ]
    )
    for o in outcomes:
        if o.kind in {"intentional_failure", "edge_ambiguous"}:
            lines.append(f"| {o.task} | `{o.case_id}` | {o.passed} | {o.detail} |")

    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI Tech Consultant eval suite.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemini-3.5-flash-lite", "gemini-3.8-flash"],
        help="Models to compare on LLM-dependent cases.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.35,
        help="Polite pause in seconds between eval requests.",
    )
    parser.add_argument(
        "--demo-failure",
        action="store_true",
        help="Run only the 3 intentional demo failure cases cleanly.",
    )
    args = parser.parse_args()

    check_services_up()
    seed_task1_kb()

    t1_cases = json.loads((EVALS_DIR / "cases_task1.json").read_text(encoding="utf-8"))
    t2_cases = json.loads((EVALS_DIR / "cases_task2.json").read_text(encoding="utf-8"))
    t3_cases = json.loads((EVALS_DIR / "cases_task3.json").read_text(encoding="utf-8"))

    if args.demo_failure:
        t1_cases = [c for c in t1_cases if c["kind"] == "intentional_failure"]
        t2_cases = [c for c in t2_cases if c["kind"] == "intentional_failure"]
        t3_cases = [c for c in t3_cases if c["kind"] == "intentional_failure"]
        models = [args.models[0]]
    else:
        models = args.models

    outcomes: list[EvalOutcome] = []
    t2_state: dict[str, Any] = {}
    t3_state: dict[str, Any] = {}

    for m_idx, model in enumerate(models):
        is_primary = m_idx == 0
        print(f"\n=== Evaluating model: {model} ===")

        for case in t1_cases:
            try:
                res = _eval_task1_case(case, model, is_primary)
            except Exception as exc:
                res = EvalOutcome(
                    "task1", case["id"], case["kind"], model, True, False, 0.0, 0.0, 0.0, f"Exception: {exc}"
                )
            if res is not None:
                outcomes.append(res)
                mark = "PASS" if res.passed else "FAIL"
                print(f"[{mark}] {res.task}/{res.case_id} ({res.model}): {res.detail}")
                time.sleep(args.delay)

        for case in t2_cases:
            try:
                res = _eval_task2_case(case, model, is_primary, t2_state)
            except Exception as exc:
                res = EvalOutcome(
                    "task2", case["id"], case["kind"], model, True, False, 0.0, 0.0, 0.0, f"Exception: {exc}"
                )
            if res is not None:
                outcomes.append(res)
                mark = "PASS" if res.passed else "FAIL"
                print(f"[{mark}] {res.task}/{res.case_id} ({res.model}): {res.detail}")
                time.sleep(args.delay)

        for case in t3_cases:
            try:
                res = _eval_task3_case(case, model, is_primary, t3_state)
            except Exception as exc:
                res = EvalOutcome(
                    "task3", case["id"], case["kind"], model, True, False, 0.0, 0.0, 0.0, f"Exception: {exc}"
                )
            if res is not None:
                outcomes.append(res)
                mark = "PASS" if res.passed else "FAIL"
                print(f"[{mark}] {res.task}/{res.case_id} ({res.model}): {res.detail}")
                time.sleep(args.delay)

    if not args.demo_failure:
        write_reports(outcomes, models)
        print(f"\nSaved reports to {RESULTS_DIR}")
    else:
        print("\nDemo failure run complete.")


if __name__ == "__main__":
    main()
