"""Configuration loader for Task 3 (Meeting-to-Scope).

Reads settings from the monorepo root `.env` file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

TASK3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK3_DIR.parent
ENV_PATH = REPO_ROOT / ".env"

if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=False)


def _is_real_key(value: str | None) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    return bool(cleaned) and not cleaned.startswith("your_")


@dataclass(frozen=True)
class Settings:
    """Typed configuration for Task 3."""

    port: int
    db_path: Path
    task1_url: str
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    openrouter_api_key: str
    openrouter_model: str
    hourly_rate_usd: float
    max_task1_checks_per_meeting: int
    transcript_chunk_chars: int
    llm_min_delay_seconds: float
    llm_max_retries: int
    llm_timeout_seconds: float

    @property
    def gemini_configured(self) -> bool:
        return _is_real_key(self.gemini_api_key)

    @property
    def groq_configured(self) -> bool:
        return _is_real_key(self.groq_api_key)

    @property
    def openrouter_configured(self) -> bool:
        return _is_real_key(self.openrouter_api_key)


def get_settings() -> Settings:
    """Build Settings from environment variables with safe defaults."""
    default_db = TASK3_DIR / "data" / "task3.db"
    db_override = os.getenv("TASK3_DB_PATH")
    db_path = Path(db_override) if db_override else default_db

    return Settings(
        port=int(os.getenv("TASK3_PORT", "8003")),
        db_path=db_path,
        task1_url=os.getenv("TASK1_URL", "http://localhost:8001").rstrip("/"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv(
            "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
        ).strip(),
        hourly_rate_usd=float(os.getenv("HOURLY_RATE_USD", "125")),
        max_task1_checks_per_meeting=int(os.getenv("MAX_TASK1_CHECKS", "10")),
        transcript_chunk_chars=int(os.getenv("TRANSCRIPT_CHUNK_CHARS", "6000")),
        llm_min_delay_seconds=float(os.getenv("LLM_MIN_DELAY_SECONDS", "0.5")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "4")),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
    )
