"""FastAPI entrypoint for Task 3: Meeting-to-Scope (port 8003)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app import db, pipeline
from app.config import Settings, TASK3_DIR, get_settings
from app.llm import LLMError, RateLimitedLLMClient
from app.task1_client import HttpTask1Client


class InitialScopeRequest(BaseModel):
    client_name: str = Field(..., min_length=2, max_length=150)
    project_name: str = Field(..., min_length=2, max_length=200)
    meeting_title: str = Field(default="Initial Discovery Call", max_length=200)
    transcript: str = Field(..., min_length=20, max_length=100000)
    model: str | None = Field(default=None)

    @field_validator("client_name", "project_name", "transcript")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("field must not be blank")
        return cleaned


class FollowupScopeRequest(BaseModel):
    meeting_title: str = Field(default="Follow-Up Scope Review", max_length=200)
    transcript: str = Field(..., min_length=20, max_length=100000)
    model: str | None = Field(default=None)

    @field_validator("transcript")
    @classmethod
    def transcript_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 20:
            raise ValueError("transcript must contain at least 20 non-whitespace characters")
        return cleaned


class ApprovalRequest(BaseModel):
    decision: Literal["approved", "changes_requested"]
    reviewer_name: str = Field(..., min_length=2, max_length=120)
    notes: str = Field(default="", max_length=2000)


def create_app(
    settings_override: Settings | None = None,
    llm_override: Any | None = None,
    task1_override: Any | None = None,
) -> FastAPI:
    """App factory so tests can inject temp DB, mock LLM, and mock Task 1 HTTP client."""
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.init_db(settings.db_path)
        yield

    app = FastAPI(
        title="Task 3: Meeting-to-Scope",
        version="1.0.0",
        description="Multi-step scoping, Task 1 product-fit check, estimator, proposal, follow-up diff, and approval gate.",
        lifespan=lifespan,
    )
    db.init_db(settings.db_path)
    app.state.settings = settings
    app.state.llm_client = llm_override or RateLimitedLLMClient(settings)
    app.state.task1_client = task1_override or HttpTask1Client(
        settings.task1_url, timeout_seconds=settings.llm_timeout_seconds
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        t1_status = await app.state.task1_client.health()
        return {
            "status": "ok",
            "service": "task3-meeting-to-scope",
            "port": settings.port,
            "db_path": str(settings.db_path),
            "task1_url": settings.task1_url,
            "task1_reachable": t1_status["reachable"],
            "llm_configured": {
                "gemini": settings.gemini_configured,
                "groq": settings.groq_configured,
                "openrouter": settings.openrouter_configured,
            },
            "stats": db.get_stats(settings.db_path),
        }

    @app.get("/projects")
    async def list_projects() -> dict[str, Any]:
        projects = db.list_projects(settings.db_path)
        return {"count": len(projects), "projects": projects}

    @app.post("/meetings/scope")
    async def create_initial_scope(req: InitialScopeRequest) -> dict[str, Any]:
        try:
            return await pipeline.run_initial_scope_pipeline(
                settings,
                app.state.llm_client,
                app.state.task1_client,
                client_name=req.client_name,
                project_name=req.project_name,
                meeting_title=req.meeting_title,
                transcript=req.transcript,
                model_override=req.model,
            )
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/projects/{project_id}/followup")
    async def process_followup(
        project_id: int, req: FollowupScopeRequest
    ) -> dict[str, Any]:
        try:
            return await pipeline.run_followup_scope_pipeline(
                settings,
                app.state.llm_client,
                app.state.task1_client,
                project_id=project_id,
                meeting_title=req.meeting_title,
                transcript=req.transcript,
                model_override=req.model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/scopes/{scope_id}")
    async def get_scope(scope_id: int) -> dict[str, Any]:
        sv = db.get_scope_version(settings.db_path, scope_id)
        if not sv:
            raise HTTPException(status_code=404, detail="Scope version not found")
        return {"scope_version": sv}

    @app.post("/scopes/{scope_id}/approve")
    async def approve_scope(scope_id: int, req: ApprovalRequest) -> dict[str, Any]:
        updated = db.record_approval_decision(
            settings.db_path,
            scope_id=scope_id,
            decision=req.decision,
            reviewer_name=req.reviewer_name.strip(),
            notes=req.notes.strip(),
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Scope version not found")
        return {"scope_version": updated}

    @app.get("/scopes/{scope_id}/export")
    async def export_client_proposal(scope_id: int) -> dict[str, Any]:
        """Enforce human approval gate: block export until status == 'approved'."""
        sv = db.get_scope_version(settings.db_path, scope_id)
        if not sv:
            raise HTTPException(status_code=404, detail="Scope version not found")
        if sv["approval_status"] != "approved" or not sv["client_ready"]:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Approval gate blocked export: scope #{scope_id} is "
                    f"'{sv['approval_status']}'. A human reviewer must approve via "
                    f"POST /scopes/{scope_id}/approve first."
                ),
            )
        return {
            "scope_id": sv["id"],
            "project_id": sv["project_id"],
            "version_number": sv["version_number"],
            "approved_by": sv["reviewer_name"],
            "approved_at": sv["approved_at"],
            "proposal": sv["proposal"],
            "tasks": sv["tasks"],
            "followup_diff": sv["followup_diff"],
            "estimated_cost_usd": sv["estimated_cost_usd"],
        }

    @app.get("/transcripts/sample")
    async def list_sample_transcripts() -> dict[str, Any]:
        t_dir = Path(TASK3_DIR) / "data" / "transcripts"
        if not t_dir.exists():
            return {"count": 0, "transcripts": []}
        items = []
        for path in sorted(t_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            items.append(
                {
                    "filename": path.name,
                    "chars": len(text),
                    "preview": text[:200],
                }
            )
        return {"count": len(items), "transcripts": items}

    return app


app = create_app()
