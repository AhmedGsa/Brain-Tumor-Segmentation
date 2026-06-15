"""Segmentation upload, job status, and result download."""

from __future__ import annotations

import re
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from app.schemas import JobStatus, SegmentJobCreated, SegmentJobListResponse, SegmentJobStatus

router = APIRouter(prefix="/api/v1", tags=["segmentation"])

REQUIRED_MODALITIES = ("t1", "t2", "t1ce", "flair")
CASE_NAME_MAX_LEN = 128


def _normalize_case_name(raw: str | None) -> str | None:
    if raw is None:
        return None
    name = raw.strip()
    if not name:
        return None
    if len(name) > CASE_NAME_MAX_LEN:
        raise HTTPException(
            status_code=400,
            detail=f"case_name must be at most {CASE_NAME_MAX_LEN} characters.",
        )
    return name


def _case_id_from_name(case_name: str) -> str:
    """Filesystem-safe id derived from the user-provided case name."""
    safe = re.sub(r"[^\w\-.]", "_", case_name.strip())
    safe = safe.strip("._")
    if not safe:
        raise HTTPException(status_code=400, detail="case_name must contain valid characters.")
    return safe[:64]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_filename(name: str) -> str:
    base = Path(name).name
    if not base or base in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid upload filename.")
    return base


def _validate_nifti_upload(upload: UploadFile, field: str, max_bytes: int) -> None:
    if upload.filename is None:
        raise HTTPException(status_code=400, detail=f"Missing filename for '{field}'.")
    fname = _safe_filename(upload.filename).lower()
    if not (fname.endswith(".nii.gz") or fname.endswith(".nii")):
        raise HTTPException(
            status_code=400,
            detail=f"'{field}' must be a NIfTI file (.nii or .nii.gz).",
        )
    if upload.size is not None and upload.size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"'{field}' exceeds upload limit ({max_bytes // (1024 * 1024)} MB).",
        )


async def _save_upload(upload: UploadFile, dest: Path, max_bytes: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(dest, "wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds limit ({max_bytes // (1024 * 1024)} MB).",
                )
            out.write(chunk)


def _run_segmentation_job(
    app,
    job_id: str,
    case_id: str,
    modality_paths: dict[str, Path],
) -> None:
    jobs = app.state.jobs
    engine = app.state.engine
    job_dir = Path(app.state.settings["jobs_dir"]) / job_id

    jobs.update(job_id, status="running", progress="loading models")
    try:
        engine.warmup()
        jobs.update(job_id, progress="running segmentation pipeline")

        result = engine.run_job(job_dir, case_id, modality_paths)

        outputs = {
            key: f"/api/v1/jobs/{job_id}/files/{Path(path).name}"
            for key, path in result["outputs"].items()
        }
        jobs.update(
            job_id,
            status="completed",
            progress="done",
            completed_at=_utc_now(),
            outputs=outputs,
            summary=result["summary"],
        )
    except Exception as exc:
        jobs.update(
            job_id,
            status="failed",
            progress="failed",
            error=str(exc),
            completed_at=_utc_now(),
        )
    finally:
        tmp_dir = job_dir / "uploads"
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/segment", response_model=SegmentJobCreated, status_code=202)
async def create_segmentation_job(
    request: Request,
    case_name: str | None = Form(
        default=None,
        description="Human-readable case name (e.g. BraTS2021_00063) shown in the jobs list",
    ),
    t1: UploadFile = File(..., description="T1-weighted NIfTI"),
    t2: UploadFile = File(..., description="T2-weighted NIfTI"),
    t1ce: UploadFile = File(..., description="T1ce (post-contrast) NIfTI"),
    flair: UploadFile = File(..., description="FLAIR NIfTI"),
) -> SegmentJobCreated:
    cfg = request.app.state.settings
    max_bytes = int(cfg.get("upload_max_mb", 512)) * 1024 * 1024
    uploads = {"t1": t1, "t2": t2, "t1ce": t1ce, "flair": flair}

    for field, upload in uploads.items():
        _validate_nifti_upload(upload, field, max_bytes)

    display_name = _normalize_case_name(case_name)
    job_id = uuid.uuid4().hex
    case_id = _case_id_from_name(display_name) if display_name else f"upload_{job_id[:8]}"
    if not display_name:
        display_name = case_id
    job_dir = Path(cfg["jobs_dir"]) / job_id
    upload_dir = job_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    modality_paths: dict[str, Path] = {}
    try:
        for mod, upload in uploads.items():
            dest = upload_dir / f"{case_id}_{mod}.nii.gz"
            await _save_upload(upload, dest, max_bytes)
            modality_paths[mod] = dest
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to store uploads: {exc}") from exc

    request.app.state.jobs.create(job_id, case_id=case_id, case_name=display_name)

    pool: ThreadPoolExecutor = request.app.state.executor
    pool.submit(_run_segmentation_job, request.app, job_id, case_id, modality_paths)

    return SegmentJobCreated(job_id=job_id, case_name=display_name, status="queued")


@router.get("/jobs", response_model=SegmentJobListResponse)
async def list_jobs(
    request: Request,
    status: JobStatus | None = Query(default=None, description="Filter by job status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> SegmentJobListResponse:
    jobs, total = request.app.state.jobs.list_all(status=status, limit=limit, offset=offset)
    return SegmentJobListResponse(
        total=total,
        limit=limit,
        offset=offset,
        jobs=[SegmentJobStatus(**j) for j in jobs],
    )


@router.get("/jobs/{job_id}", response_model=SegmentJobStatus)
async def get_job_status(request: Request, job_id: str) -> SegmentJobStatus:
    record = request.app.state.jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return SegmentJobStatus(**record)


def _resolve_job_file_path(
    job_dir: Path,
    safe_name: str,
    case_id: str | None,
    settings: dict,
) -> Path | None:
    path = job_dir / "output" / safe_name
    if path.is_file():
        return path

    if not case_id:
        return None

    if safe_name == "reference_mri.nii.gz":
        wt_mod = str(settings.get("wt_modality", "flair"))
        legacy = job_dir / "nifti" / case_id / f"{case_id}_{wt_mod}.nii.gz"
        return legacy if legacy.is_file() else None

    if safe_name.startswith("mri_") and safe_name.endswith(".nii.gz"):
        mod = safe_name[4:-7]
        if mod:
            legacy = job_dir / "nifti" / case_id / f"{case_id}_{mod}.nii.gz"
            return legacy if legacy.is_file() else None

    return None


@router.get("/jobs/{job_id}/files/{filename}")
async def download_job_file(request: Request, job_id: str, filename: str) -> FileResponse:
    record = request.app.state.jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Job not completed yet.")

    safe_name = _safe_filename(filename)
    job_dir = Path(request.app.state.settings["jobs_dir"]) / job_id
    path = _resolve_job_file_path(
        job_dir,
        safe_name,
        record.get("case_id"),
        request.app.state.settings,
    )
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    media = "application/gzip" if safe_name.endswith(".gz") else "application/octet-stream"
    return FileResponse(path, media_type=media, filename=safe_name)
