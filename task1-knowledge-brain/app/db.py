"""SQLite persistence layer for Task 1 (Knowledge Brain).

Stores:
- `pages` (+ FTS5 index): ingested sitemap pages, image descriptions, and content hashes.
- `learned_qa` (+ FTS5 index): expert answers saved via POST /learn.
- `human_tasks`: questions escalated for human review when Task 1 is unsure.
- `ingest_jobs` & `ingest_diffs`: checkpoint/resume state and daily diff history.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path) -> None:
    """Create parent directory, SQLite tables, and FTS5 indexes if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE NOT NULL,
                sitemap_url TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                meta_description TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL DEFAULT '',
                image_notes TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL DEFAULT '',
                lastmod TEXT NOT NULL DEFAULT '',
                is_active INTEGER NOT NULL DEFAULT 1,
                last_ingested_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
                url,
                title,
                meta_description,
                content,
                image_notes,
                content='pages',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS pages_ai AFTER INSERT ON pages BEGIN
                INSERT INTO pages_fts(rowid, url, title, meta_description, content, image_notes)
                VALUES (new.id, new.url, new.title, new.meta_description, new.content, new.image_notes);
            END;

            CREATE TRIGGER IF NOT EXISTS pages_ad AFTER DELETE ON pages BEGIN
                INSERT INTO pages_fts(pages_fts, rowid, url, title, meta_description, content, image_notes)
                VALUES ('delete', old.id, old.url, old.title, old.meta_description, old.content, old.image_notes);
            END;

            CREATE TRIGGER IF NOT EXISTS pages_au AFTER UPDATE ON pages BEGIN
                INSERT INTO pages_fts(pages_fts, rowid, url, title, meta_description, content, image_notes)
                VALUES ('delete', old.id, old.url, old.title, old.meta_description, old.content, old.image_notes);
                INSERT INTO pages_fts(rowid, url, title, meta_description, content, image_notes)
                VALUES (new.id, new.url, new.title, new.meta_description, new.content, new.image_notes);
            END;

            CREATE TABLE IF NOT EXISTS learned_qa (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '',
                source_task_id INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS learned_fts USING fts5(
                question,
                answer,
                tags,
                content='learned_qa',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS learned_ai AFTER INSERT ON learned_qa BEGIN
                INSERT INTO learned_fts(rowid, question, answer, tags)
                VALUES (new.id, new.question, new.answer, new.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS learned_ad AFTER DELETE ON learned_qa BEGIN
                INSERT INTO learned_fts(learned_fts, rowid, question, answer, tags)
                VALUES ('delete', old.id, old.question, old.answer, old.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS learned_au AFTER UPDATE ON learned_qa BEGIN
                INSERT INTO learned_fts(learned_fts, rowid, question, answer, tags)
                VALUES ('delete', old.id, old.question, old.answer, old.tags);
                INSERT INTO learned_fts(rowid, question, answer, tags)
                VALUES (new.id, new.question, new.answer, new.tags);
            END;

            CREATE TABLE IF NOT EXISTS human_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                context_summary TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'open',
                resolved_qa_id INTEGER,
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS ingest_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sitemap_url TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'running',
                discovered_urls_json TEXT NOT NULL DEFAULT '[]',
                processed_count INTEGER NOT NULL DEFAULT 0,
                added_count INTEGER NOT NULL DEFAULT 0,
                updated_count INTEGER NOT NULL DEFAULT 0,
                unchanged_count INTEGER NOT NULL DEFAULT 0,
                removed_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                was_capped INTEGER NOT NULL DEFAULT 0,
                last_error TEXT NOT NULL DEFAULT '',
                started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ingest_diffs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id INTEGER NOT NULL,
                url TEXT NOT NULL,
                change_type TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES ingest_jobs(id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()


@contextmanager
def get_conn(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory set to sqlite3.Row."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _to_fts_query(raw_query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 OR query of alphanumeric tokens."""
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", raw_query.lower())
    # Deduplicate while preserving order; limit to 12 terms for fast FTS lookups.
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= 12:
            break
    return " OR ".join(f'"{tok}"' for tok in seen)


def search_learned_qa(db_path: Path, query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search expert-verified answers first using FTS5 BM25 ranking."""
    fts_q = _to_fts_query(query)
    if not fts_q:
        return []
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT l.id, l.question, l.answer, l.tags, l.created_at,
                   bm25(learned_fts) AS rank
            FROM learned_fts
            JOIN learned_qa l ON l.id = learned_fts.rowid
            WHERE learned_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def search_pages(db_path: Path, query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search active ingested pages using FTS5 BM25 ranking."""
    fts_q = _to_fts_query(query)
    if not fts_q:
        return []
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.url, p.title, p.meta_description, p.content, p.image_notes,
                   p.last_ingested_at, bm25(pages_fts) AS rank
            FROM pages_fts
            JOIN pages p ON p.id = pages_fts.rowid
            WHERE pages_fts MATCH ? AND p.is_active = 1
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def upsert_page(
    db_path: Path,
    *,
    url: str,
    sitemap_url: str,
    title: str,
    meta_description: str,
    content: str,
    image_notes: str,
    content_hash: str,
    lastmod: str = "",
) -> str:
    """Insert or update a page. Returns 'added', 'updated', or 'unchanged'."""
    now = utc_now_iso()
    with get_conn(db_path) as conn:
        existing = conn.execute(
            "SELECT id, content_hash, is_active FROM pages WHERE url = ?",
            (url,),
        ).fetchone()

        if existing is None:
            conn.execute(
                """
                INSERT INTO pages (
                    url, sitemap_url, title, meta_description, content,
                    image_notes, content_hash, lastmod, is_active, last_ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    url,
                    sitemap_url,
                    title,
                    meta_description,
                    content,
                    image_notes,
                    content_hash,
                    lastmod,
                    now,
                ),
            )
            return "added"

        if existing["content_hash"] == content_hash and existing["is_active"] == 1:
            conn.execute(
                "UPDATE pages SET last_ingested_at = ?, sitemap_url = ? WHERE id = ?",
                (now, sitemap_url, existing["id"]),
            )
            return "unchanged"

        conn.execute(
            """
            UPDATE pages
            SET sitemap_url = ?, title = ?, meta_description = ?, content = ?,
                image_notes = ?, content_hash = ?, lastmod = ?, is_active = 1,
                last_ingested_at = ?
            WHERE id = ?
            """,
            (
                sitemap_url,
                title,
                meta_description,
                content,
                image_notes,
                content_hash,
                lastmod,
                now,
                existing["id"],
            ),
        )
        return "updated"


def mark_removed_pages(
    db_path: Path, sitemap_url: str, active_urls: set[str]
) -> list[str]:
    """Mark pages from `sitemap_url` no longer present in the full sitemap as inactive."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT id, url FROM pages WHERE sitemap_url = ? AND is_active = 1",
            (sitemap_url,),
        ).fetchall()
        removed_urls: list[str] = []
        now = utc_now_iso()
        for row in rows:
            if row["url"] not in active_urls:
                conn.execute(
                    "UPDATE pages SET is_active = 0, last_ingested_at = ? WHERE id = ?",
                    (now, row["id"]),
                )
                removed_urls.append(row["url"])
        return removed_urls


def create_human_task(db_path: Path, question: str, context_summary: str) -> int:
    """Create an open human-escalation task and return its ID."""
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO human_tasks (question, context_summary, status, created_at)
            VALUES (?, ?, 'open', ?)
            """,
            (question, context_summary, utc_now_iso()),
        )
        return int(cur.lastrowid)


def insert_learned_qa(
    db_path: Path,
    *,
    question: str,
    answer: str,
    tags: list[str] | None = None,
    human_task_id: int | None = None,
) -> tuple[int, int | None]:
    """Store an expert answer and optionally resolve the linked human task."""
    now = utc_now_iso()
    tag_str = ", ".join(t.strip() for t in (tags or []) if t.strip())
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO learned_qa (question, answer, tags, source_task_id, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (question, answer, tag_str, human_task_id, now),
        )
        qa_id = int(cur.lastrowid)

        resolved_task_id: int | None = None
        if human_task_id is not None:
            res = conn.execute(
                """
                UPDATE human_tasks
                SET status = 'resolved', resolved_qa_id = ?, resolved_at = ?
                WHERE id = ? AND status = 'open'
                """,
                (qa_id, now, human_task_id),
            )
            if res.rowcount > 0:
                resolved_task_id = human_task_id
        return qa_id, resolved_task_id


def get_stats(db_path: Path) -> dict[str, int]:
    """Return lightweight row counts for /health."""
    with get_conn(db_path) as conn:
        active_pages = conn.execute(
            "SELECT COUNT(*) FROM pages WHERE is_active = 1"
        ).fetchone()[0]
        learned_count = conn.execute("SELECT COUNT(*) FROM learned_qa").fetchone()[0]
        open_tasks = conn.execute(
            "SELECT COUNT(*) FROM human_tasks WHERE status = 'open'"
        ).fetchone()[0]
        ingest_jobs = conn.execute("SELECT COUNT(*) FROM ingest_jobs").fetchone()[0]
    return {
        "active_pages": int(active_pages),
        "learned_qa": int(learned_count),
        "open_human_tasks": int(open_tasks),
        "ingest_jobs": int(ingest_jobs),
    }


def list_human_tasks(db_path: Path, status: str | None = None) -> list[dict[str, Any]]:
    """Return human tasks ordered newest first."""
    with get_conn(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM human_tasks WHERE status = ? ORDER BY id DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM human_tasks ORDER BY id DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def get_resumable_job(db_path: Path, sitemap_url: str) -> dict[str, Any] | None:
    """Return the latest interrupted/running ingest job for a sitemap, if any."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM ingest_jobs
            WHERE sitemap_url = ? AND status IN ('running', 'interrupted')
            ORDER BY id DESC LIMIT 1
            """,
            (sitemap_url,),
        ).fetchone()
    if row is None:
        return None
    data = dict(row)
    data["discovered_urls"] = json.loads(data.pop("discovered_urls_json"))
    return data


def create_ingest_job(
    db_path: Path, sitemap_url: str, discovered_urls: list[dict[str, str]], was_capped: bool
) -> int:
    """Create a new ingest job checkpoint row."""
    now = utc_now_iso()
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO ingest_jobs (
                sitemap_url, status, discovered_urls_json, was_capped, started_at, updated_at
            ) VALUES (?, 'running', ?, ?, ?, ?)
            """,
            (sitemap_url, json.dumps(discovered_urls), int(was_capped), now, now),
        )
        return int(cur.lastrowid)


def update_ingest_checkpoint(
    db_path: Path,
    job_id: int,
    *,
    status: str | None = None,
    processed_count: int | None = None,
    added_count: int | None = None,
    updated_count: int | None = None,
    unchanged_count: int | None = None,
    removed_count: int | None = None,
    failed_count: int | None = None,
    last_error: str | None = None,
) -> None:
    """Persist checkpoint counters after each batch so ingestion can safely resume."""
    fields: list[str] = ["updated_at = ?"]
    values: list[Any] = [utc_now_iso()]

    mapping = {
        "status": status,
        "processed_count": processed_count,
        "added_count": added_count,
        "updated_count": updated_count,
        "unchanged_count": unchanged_count,
        "removed_count": removed_count,
        "failed_count": failed_count,
        "last_error": last_error,
    }
    for col, val in mapping.items():
        if val is not None:
            fields.append(f"{col} = ?")
            values.append(val)

    values.append(job_id)
    with get_conn(db_path) as conn:
        conn.execute(
            f"UPDATE ingest_jobs SET {', '.join(fields)} WHERE id = ?",
            values,
        )


def record_ingest_diff(db_path: Path, job_id: int, url: str, change_type: str) -> None:
    """Record an added/updated/removed URL event for daily diff auditing."""
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ingest_diffs (job_id, url, change_type, recorded_at)
            VALUES (?, ?, ?, ?)
            """,
            (job_id, url, change_type, utc_now_iso()),
        )


def get_latest_ingest_status(db_path: Path) -> dict[str, Any] | None:
    """Fetch the latest ingest job along with its diff entries."""
    with get_conn(db_path) as conn:
        job = conn.execute(
            "SELECT * FROM ingest_jobs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if job is None:
            return None
        diffs = conn.execute(
            """
            SELECT url, change_type, recorded_at
            FROM ingest_diffs
            WHERE job_id = ?
            ORDER BY id DESC
            LIMIT 100
            """,
            (job["id"],),
        ).fetchall()
    result = dict(job)
    urls = json.loads(result.pop("discovered_urls_json", "[]"))
    result["total_discovered"] = len(urls)
    result["recent_diffs"] = [dict(d) for d in diffs]
    return result
