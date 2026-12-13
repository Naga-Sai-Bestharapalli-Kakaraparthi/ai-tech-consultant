"""SQLite persistence layer for Task 3 (Meeting-to-Scope).

Stores:
- `projects`: client projects tracked across initial + follow-up meetings.
- `meetings`: raw transcripts and meeting types ('initial' or 'followup').
- `scope_versions`: versioned Scope of Work, task breakdown, proposal, follow-up
  change diff, and human approval gate status (`pending_approval`, `approved`,
  `changes_requested`).
- `approval_events`: audit trail of reviewer approvals / change requests.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path) -> None:
    """Create tables if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_name TEXT NOT NULL,
                project_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL,
                meeting_type TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                transcript TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS scope_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL,
                meeting_id INTEGER NOT NULL,
                version_number INTEGER NOT NULL,
                is_followup INTEGER NOT NULL DEFAULT 0,
                scope_json TEXT NOT NULL,
                tasks_json TEXT NOT NULL,
                proposal_json TEXT NOT NULL,
                followup_diff_json TEXT NOT NULL DEFAULT '{}',
                total_hours_min REAL NOT NULL DEFAULT 0.0,
                total_hours_max REAL NOT NULL DEFAULT 0.0,
                total_hours_likely REAL NOT NULL DEFAULT 0.0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                llm_cost_usd REAL NOT NULL DEFAULT 0.0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                model_used TEXT NOT NULL DEFAULT '',
                approval_status TEXT NOT NULL DEFAULT 'pending_approval',
                client_ready INTEGER NOT NULL DEFAULT 0,
                reviewer_name TEXT NOT NULL DEFAULT '',
                reviewer_notes TEXT NOT NULL DEFAULT '',
                approved_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
                FOREIGN KEY (meeting_id) REFERENCES meetings(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS approval_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope_version_id INTEGER NOT NULL,
                decision TEXT NOT NULL,
                reviewer_name TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (scope_version_id) REFERENCES scope_versions(id) ON DELETE CASCADE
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


def create_project(db_path: Path, client_name: str, project_name: str) -> int:
    """Create a project and return its ID."""
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO projects (client_name, project_name, created_at) VALUES (?, ?, ?)",
            (client_name, project_name, utc_now_iso()),
        )
        return int(cur.lastrowid)


def get_project(db_path: Path, project_id: int) -> dict[str, Any] | None:
    """Fetch a project by ID."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
    return dict(row) if row else None


def list_projects(db_path: Path) -> list[dict[str, Any]]:
    """List projects with latest scope version summary."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM scope_versions sv WHERE sv.project_id = p.id) AS scope_count,
                   (SELECT approval_status FROM scope_versions sv WHERE sv.project_id = p.id ORDER BY sv.version_number DESC LIMIT 1) AS latest_approval_status
            FROM projects p
            ORDER BY p.id DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def create_meeting(
    db_path: Path,
    *,
    project_id: int,
    meeting_type: str,
    title: str,
    transcript: str,
) -> int:
    """Store a meeting transcript and return its ID."""
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO meetings (project_id, meeting_type, title, transcript, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (project_id, meeting_type, title, transcript, utc_now_iso()),
        )
        return int(cur.lastrowid)


def get_next_version_number(db_path: Path, project_id: int) -> int:
    """Return the next version_number for a project."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(version_number), 0) AS max_v FROM scope_versions WHERE project_id = ?",
            (project_id,),
        ).fetchone()
    return int(row["max_v"]) + 1


def insert_scope_version(
    db_path: Path,
    *,
    project_id: int,
    meeting_id: int,
    version_number: int,
    is_followup: bool,
    scope: dict[str, Any],
    tasks: list[dict[str, Any]],
    proposal: dict[str, Any],
    followup_diff: dict[str, Any],
    total_hours_min: float,
    total_hours_max: float,
    total_hours_likely: float,
    estimated_cost_usd: float,
    llm_cost_usd: float,
    latency_ms: float,
    model_used: str,
) -> int:
    """Save a new scope version starting in `pending_approval` state."""
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scope_versions (
                project_id, meeting_id, version_number, is_followup,
                scope_json, tasks_json, proposal_json, followup_diff_json,
                total_hours_min, total_hours_max, total_hours_likely,
                estimated_cost_usd, llm_cost_usd, latency_ms, model_used,
                approval_status, client_ready, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_approval', 0, ?)
            """,
            (
                project_id,
                meeting_id,
                version_number,
                int(is_followup),
                json.dumps(scope),
                json.dumps(tasks),
                json.dumps(proposal),
                json.dumps(followup_diff),
                total_hours_min,
                total_hours_max,
                total_hours_likely,
                estimated_cost_usd,
                llm_cost_usd,
                latency_ms,
                model_used,
                utc_now_iso(),
            ),
        )
        return int(cur.lastrowid)


def _deserialize_scope_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["scope"] = json.loads(data.pop("scope_json"))
    data["tasks"] = json.loads(data.pop("tasks_json"))
    data["proposal"] = json.loads(data.pop("proposal_json"))
    data["followup_diff"] = json.loads(data.pop("followup_diff_json"))
    data["is_followup"] = bool(data["is_followup"])
    data["client_ready"] = bool(data["client_ready"])
    return data


def get_scope_version(db_path: Path, scope_id: int) -> dict[str, Any] | None:
    """Fetch a deserialized scope version by ID."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM scope_versions WHERE id = ?", (scope_id,)
        ).fetchone()
    return _deserialize_scope_row(row) if row else None


def get_latest_scope_for_project(
    db_path: Path, project_id: int
) -> dict[str, Any] | None:
    """Fetch the latest scope version for a project (prefers approved if present, else latest)."""
    with get_conn(db_path) as conn:
        approved = conn.execute(
            """
            SELECT * FROM scope_versions
            WHERE project_id = ? AND approval_status = 'approved'
            ORDER BY version_number DESC LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        if approved:
            return _deserialize_scope_row(approved)
        latest = conn.execute(
            """
            SELECT * FROM scope_versions
            WHERE project_id = ?
            ORDER BY version_number DESC LIMIT 1
            """,
            (project_id,),
        ).fetchone()
    return _deserialize_scope_row(latest) if latest else None


def record_approval_decision(
    db_path: Path,
    *,
    scope_id: int,
    decision: str,
    reviewer_name: str,
    notes: str,
) -> dict[str, Any] | None:
    """Update human approval gate status (`approved` or `changes_requested`)."""
    now = utc_now_iso()
    client_ready = 1 if decision == "approved" else 0
    approved_at = now if decision == "approved" else None

    with get_conn(db_path) as conn:
        res = conn.execute(
            """
            UPDATE scope_versions
            SET approval_status = ?, client_ready = ?, reviewer_name = ?,
                reviewer_notes = ?, approved_at = ?
            WHERE id = ?
            """,
            (decision, client_ready, reviewer_name, notes, approved_at, scope_id),
        )
        if res.rowcount == 0:
            return None
        conn.execute(
            """
            INSERT INTO approval_events (scope_version_id, decision, reviewer_name, notes, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (scope_id, decision, reviewer_name, notes, now),
        )
    return get_scope_version(db_path, scope_id)


def get_stats(db_path: Path) -> dict[str, int]:
    """Return lightweight row counts for /health."""
    with get_conn(db_path) as conn:
        projects = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        meetings = conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
        scopes = conn.execute("SELECT COUNT(*) FROM scope_versions").fetchone()[0]
        pending = conn.execute(
            "SELECT COUNT(*) FROM scope_versions WHERE approval_status = 'pending_approval'"
        ).fetchone()[0]
        approved = conn.execute(
            "SELECT COUNT(*) FROM scope_versions WHERE approval_status = 'approved'"
        ).fetchone()[0]
    return {
        "projects": int(projects),
        "meetings": int(meetings),
        "scope_versions": int(scopes),
        "pending_approval": int(pending),
        "approved": int(approved),
    }
