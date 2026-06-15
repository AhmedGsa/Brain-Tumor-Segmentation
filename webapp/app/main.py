"""
UniverSeg tumour segmentation API.

Run from the webapp directory:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

WEBAPP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WEBAPP_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import load_settings  # noqa: E402
from app.jobs import JobStore  # noqa: E402
from app.pipeline import SegmentationEngine  # noqa: E402
from app.routers import health, segment  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    jobs_dir = Path(settings["jobs_dir"])
    jobs_dir.mkdir(parents=True, exist_ok=True)

    app.state.settings = settings
    app.state.jobs = JobStore(settings["db_path"])
    app.state.engine = SegmentationEngine(settings)
    app.state.executor = ThreadPoolExecutor(max_workers=1)

    yield

    app.state.executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="UniverSeg Segmentation API",
    description=(
        "Upload T1, T2, T1ce, and FLAIR NIfTI volumes to run the frozen "
        "UniverSeg whole-tumour + subregion segmentation pipeline."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

_settings = load_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.get("cors_origins", ["http://localhost:3000"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(segment.router)


@app.get("/")
async def root():
    return {
        "service": "UniverSeg Segmentation API",
        "docs": "/docs",
        "health": "/health",
        "segment": "POST /api/v1/segment",
    }
