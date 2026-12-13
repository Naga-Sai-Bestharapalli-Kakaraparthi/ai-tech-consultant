"""Configuration loader for Task 1 (Knowledge Brain).

Reads settings from the monorepo root `.env` file so ports, API keys,
and rate-limit parameters are managed in one place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Resolve paths relative to `task1-knowledge-brain/` and monorepo root.
TASK1_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK1_DIR.parent
ENV_PATH = REPO_ROOT / ".env"

# Load root .env if present (does not overwrite already-exported env vars).
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=False)


def _is_real_key(value: str | None) -> bool:
    """Return True if an API key looks configured (non-empty and not placeholder)."""
    if not value:
        return False
    cleaned = value.strip()
    return bool(cleaned) and not cleaned.startswith("your_")


@dataclass(frozen=True)
class Settings:
    """Typed application configuration for Task 1."""

    port: int
    db_path: Path
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    openrouter_api_key: str
    openrouter_model: str
    default_sitemap_url: str
    crawl_delay_seconds: float
    max_ingest_pages: int
    max_images_per_page: int
    confidence_threshold: float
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
    default_db = TASK1_DIR / "data" / "task1.db"
    db_override = os.getenv("TASK1_DB_PATH")
    db_path = Path(db_override) if db_override else default_db

    return Settings(
        port=int(os.getenv("TASK1_PORT", "8001")),
        db_path=db_path,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv(
            "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
        ).strip(),
        default_sitemap_url=os.getenv(
            "DEFAULT_SITEMAP_URL",
            "https://support.brilliantdirectories.com/support/sitemap.xml",
        ).strip(),
        crawl_delay_seconds=float(os.getenv("CRAWL_DELAY_SECONDS", "0.5")),
        max_ingest_pages=int(os.getenv("MAX_INGEST_PAGES", "25")),
        max_images_per_page=int(os.getenv("MAX_IMAGES_PER_PAGE", "2")),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.55")),
        llm_min_delay_seconds=float(os.getenv("LLM_MIN_DELAY_SECONDS", "0.5")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "4")),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
    )
