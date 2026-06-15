"""Pydantic models for API request/response bodies."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


JobStatus = Literal["queued", "running", "completed", "failed"]


class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: bool = False
    device: str | None = None
    support_cases: int = 0


class SegmentJobCreated(BaseModel):
    job_id: str
    case_name: str | None = None
    status: JobStatus = "queued"
    message: str = "Segmentation job queued."


class SegmentJobStatus(BaseModel):
    job_id: str
    case_name: str | None = None
    case_id: str | None = None
    status: JobStatus
    progress: str | None = None
    error: str | None = None
    created_at: str | None = None
    completed_at: str | None = None
    outputs: dict[str, str] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)


class SegmentJobListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    jobs: list[SegmentJobStatus] = Field(default_factory=list)
