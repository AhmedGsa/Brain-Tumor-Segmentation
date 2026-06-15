"""In-memory job registry (replace with Redis/DB for production)."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, job_id: str) -> dict[str, Any]:
        record = {
            "job_id": job_id,
            "status": "queued",
            "progress": "queued",
            "error": None,
            "created_at": _utc_now(),
            "completed_at": None,
            "outputs": {},
            "summary": {},
        }
        with self._lock:
            self._jobs[job_id] = record
        return record

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec else None

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            rec.update(fields)
            return dict(rec)
