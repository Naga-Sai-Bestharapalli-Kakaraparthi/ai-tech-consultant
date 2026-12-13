"""FastAPI entrypoint for Task 1: Knowledge Brain (port 8001)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from app import db, ingest, qa
from app.config import Settings, get_settings
from app.llm import RateLimitedLLMClient


class IngestRequest(BaseModel):
    sitemap_url: str | None = Field(
        default=None, description="Override DEFAULT_SITEMAP_URL from .env"
    )
    max_pages: int | None = Field(
        default=None, ge=0, le=500, description="0 means unlimited; default comes from .env"
    )
    batch_size: int = Field(default=5, ge=1, le=25)
    resume: bool = Field(default=True, description="Resume interrupted job if present")
    describe_images: bool = Field(
        default=True, description="Include alt text + optional Gemini Vision captions"
    )


class ManualPageRequest(BaseModel):
    url: str = Field(..., min_length=3, max_length=500)
    title: str = Field(..., min_length=1, max_length=300)
    content: str = Field(..., min_length=1, max_length=30000)
    meta_description: str = Field(default="", max_length=1000)
    image_notes: str = Field(default="", max_length=3000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    model: str | None = Field(
        default=None,
        description="Optional model override (used by Milestone 4 multi-model evals)",
    )

    @field_validator("question")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("question must contain at least 2 non-whitespace characters")
        return cleaned


class LearnRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    answer: str = Field(..., min_length=2, max_length=8000)
    tags: list[str] = Field(default_factory=list)
    human_task_id: int | None = Field(default=None, ge=1)

    @field_validator("question", "answer")
    @classmethod
    def non_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("field must not be blank")
        return cleaned


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """App factory so tests can inject an isolated temporary DB and Settings."""
    settings = settings_override or get_settings()
    llm_client = RateLimitedLLMClient(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.init_db(settings.db_path)
        yield

    app = FastAPI(
        title="Task 1: Knowledge Brain",
        version="1.0.0",
        description="Polite sitemap ingestion, grounded Q&A, escalation, and learning memory.",
        lifespan=lifespan,
    )
    # Ensure DB exists even if TestClient doesn't trigger lifespan or calls directly.
    db.init_db(settings.db_path)
    app.state.settings = settings
    app.state.llm_client = llm_client

    @app.get("/health")
    async def health() -> dict[str, Any]:
        stats = db.get_stats(settings.db_path)
        return {
            "status": "ok",
            "service": "task1-knowledge-brain",
            "port": settings.port,
            "db_path": str(settings.db_path),
            "llm_configured": {
                "gemini": settings.gemini_configured,
                "groq": settings.groq_configured,
                "openrouter": settings.openrouter_configured,
            },
            "default_model": settings.gemini_model,
            "stats": stats,
        }

    @app.post("/ingest")
    async def trigger_ingest(req: IngestRequest) -> dict[str, Any]:
        try:
            return await ingest.run_sitemap_ingest(
                settings,
                app.state.llm_client,
                sitemap_url=req.sitemap_url,
                max_pages=req.max_pages,
                batch_size=req.batch_size,
                resume=req.resume,
                describe_images=req.describe_images,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Failed fetching sitemap: {exc}"
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Ingest error: {exc}"
            ) from exc

    @app.get("/ingest/status")
    async def ingest_status() -> dict[str, Any]:
        latest = db.get_latest_ingest_status(settings.db_path)
        if not latest:
            return {"status": "no_jobs_yet"}
        return latest

    @app.post("/ingest/manual")
    async def ingest_manual(req: ManualPageRequest) -> dict[str, str]:
        return ingest.ingest_manual_page(
            settings,
            url=req.url.strip(),
            title=req.title.strip(),
            content=req.content.strip(),
            meta_description=req.meta_description.strip(),
            image_notes=req.image_notes.strip(),
        )

    @app.post("/ask")
    async def ask(req: AskRequest) -> dict[str, Any]:
        return await qa.answer_question(
            settings,
            app.state.llm_client,
            question=req.question,
            model_override=req.model,
        )

    @app.post("/learn")
    async def learn(req: LearnRequest) -> dict[str, Any]:
        return qa.learn_answer(
            settings,
            question=req.question,
            answer=req.answer,
            tags=req.tags,
            human_task_id=req.human_task_id,
        )

    @app.get("/human-tasks")
    async def get_human_tasks(
        status: str | None = Query(default=None, pattern="^(open|resolved)$")
    ) -> dict[str, Any]:
        tasks = db.list_human_tasks(settings.db_path, status=status)
        return {"count": len(tasks), "tasks": tasks}

    return app


app = create_app()
