"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    engine = getattr(request.app.state, "engine", None)
    cfg = getattr(request.app.state, "settings", {})
    device = None
    if engine is not None and engine.device is not None:
        device = str(engine.device)
    return HealthResponse(
        status="ok",
        models_loaded=bool(engine and engine.is_ready),
        device=device,
        support_cases=len(cfg.get("support_case_ids", [])),
    )
