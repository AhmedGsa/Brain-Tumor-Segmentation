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

    def create(self, job_id: str, **extra: Any) -> dict[str, Any]:
        record = {
            "job_id": job_id,
            "case_name": extra.pop("case_name", None),
            "case_id": extra.pop("case_id", None),
            "status": "queued",
            "progress": "queued",
            "error": None,
            "created_at": _utc_now(),
            "completed_at": None,
            "outputs": {},
            "summary": {},
        }
        record.update(extra)
        with self._lock:
            self._jobs[job_id] = record
        return record

    def list_all(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            records = [dict(r) for r in self._jobs.values()]

        if status is not None:
            records = [r for r in records if r.get("status") == status]

        records.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        total = len(records)
        page = records[offset : offset + limit]
        return page, total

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
