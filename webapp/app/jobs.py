"""SQLite-backed job registry."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {})


def _json_loads(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        loaded = json.loads(value)
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        return {}


def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "job_id": row["job_id"],
        "case_name": row["case_name"],
        "case_id": row["case_id"],
        "status": row["status"],
        "progress": row["progress"],
        "error": row["error"],
        "created_at": row["created_at"],
        "completed_at": row["completed_at"],
        "outputs": _json_loads(row["outputs_json"]),
        "summary": _json_loads(row["summary_json"]),
    }


class JobStore:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()
        self._reconcile_interrupted_jobs()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        case_name TEXT,
                        case_id TEXT,
                        status TEXT NOT NULL,
                        progress TEXT,
                        error TEXT,
                        created_at TEXT NOT NULL,
                        completed_at TEXT,
                        outputs_json TEXT NOT NULL DEFAULT '{}',
                        summary_json TEXT NOT NULL DEFAULT '{}'
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)"
                )
                conn.commit()
            finally:
                conn.close()

    def _reconcile_interrupted_jobs(self) -> None:
        """Mark in-flight jobs as failed after an API restart."""
        now = _utc_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'failed',
                        progress = 'failed',
                        error = 'Interrupted by server restart',
                        completed_at = ?
                    WHERE status IN ('queued', 'running')
                    """,
                    (now,),
                )
                conn.commit()
            finally:
                conn.close()

    def create(self, job_id: str, **extra: Any) -> dict[str, Any]:
        record = {
            "job_id": job_id,
            "case_name": extra.pop("case_name", None),
            "case_id": extra.pop("case_id", None),
            "status": extra.pop("status", "queued"),
            "progress": extra.pop("progress", "queued"),
            "error": extra.pop("error", None),
            "created_at": extra.pop("created_at", _utc_now()),
            "completed_at": extra.pop("completed_at", None),
            "outputs": extra.pop("outputs", {}),
            "summary": extra.pop("summary", {}),
        }
        if extra:
            record.update(extra)

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, case_name, case_id, status, progress, error,
                        created_at, completed_at, outputs_json, summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["job_id"],
                        record["case_name"],
                        record["case_id"],
                        record["status"],
                        record["progress"],
                        record["error"],
                        record["created_at"],
                        record["completed_at"],
                        _json_dumps(record["outputs"]),
                        _json_dumps(record["summary"]),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return dict(record)

    def list_all(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where = ""
        params: list[Any] = []
        if status is not None:
            where = "WHERE status = ?"
            params.append(status)

        with self._lock:
            conn = self._connect()
            try:
                total = conn.execute(
                    f"SELECT COUNT(*) FROM jobs {where}",
                    params,
                ).fetchone()[0]
                rows = conn.execute(
                    f"""
                    SELECT * FROM jobs
                    {where}
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    [*params, limit, offset],
                ).fetchall()
            finally:
                conn.close()

        return [_row_to_record(row) for row in rows], int(total)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
            finally:
                conn.close()
        return _row_to_record(row) if row else None

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get(job_id)

        current = self.get(job_id)
        if current is None:
            return None

        current.update(fields)

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE jobs SET
                        case_name = ?,
                        case_id = ?,
                        status = ?,
                        progress = ?,
                        error = ?,
                        created_at = ?,
                        completed_at = ?,
                        outputs_json = ?,
                        summary_json = ?
                    WHERE job_id = ?
                    """,
                    (
                        current.get("case_name"),
                        current.get("case_id"),
                        current["status"],
                        current.get("progress"),
                        current.get("error"),
                        current.get("created_at"),
                        current.get("completed_at"),
                        _json_dumps(current.get("outputs")),
                        _json_dumps(current.get("summary")),
                        job_id,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return dict(current)
