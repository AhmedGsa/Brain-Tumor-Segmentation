# UniverSeg Segmentation API

FastAPI service that accepts four MRI sequences (T1, T2, T1ce, FLAIR) as NIfTI uploads and runs the frozen UniverSeg pipeline:

- **Whole tumour (WT):** MedSigLIP + pool-cluster on FLAIR
- **Subregions (necrosis, edema, enhancing):** ResNet embed-diverse per modality + weighted fusion
- **Output:** BraTS-style label map (`0` background, `1` necrosis, `2` edema, `3` enhancing) plus probability maps

A React frontend lives in `frontend/` (Next.js + shadcn/ui). See [frontend/README.md](frontend/README.md).

**Handoff / deployment:** [../docs/HANDOFF.md](../docs/HANDOFF.md) and [../docs/deployment.md](../docs/deployment.md).

## Setup

From the repository root:

```bash
pip install -r requirements.txt
pip install -r webapp/requirements.txt
```

`sentencepiece` is required for MedSigLIP (SigLIP tokenizer). If segmentation fails with a SentencePiece error, run `pip install sentencepiece` in the same Python env as uvicorn.

Edit `webapp/config.yaml` if needed (checkpoint path, support slices, fusion weights).

Set `HF_TOKEN` in the environment for MedSigLIP (or use `huggingface-cli login`). Do not commit tokens.

Ensure support slice archives exist under `data/slices_{modality}/` and the UniverSeg checkpoint is available.

## Run

```bash
cd webapp
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open interactive docs at [http://localhost:8000/docs](http://localhost:8000/docs).

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Service health and model readiness |
| `POST` | `/api/v1/segment` | Upload 4 NIfTI files (`t1`, `t2`, `t1ce`, `flair`) |
| `GET` | `/api/v1/jobs` | List all jobs (newest first; optional `status`, `limit`, `offset`) |
| `GET` | `/api/v1/jobs/{job_id}` | Poll job status |
| `GET` | `/api/v1/jobs/{job_id}/files/{filename}` | Download result file |

### Example (curl)

```bash
curl -X POST "http://localhost:8000/api/v1/segment" \
  -F "case_name=BraTS2021_00063" \
  -F "t1=@/path/to/t1.nii.gz" \
  -F "t2=@/path/to/t2.nii.gz" \
  -F "t1ce=@/path/to/t1ce.nii.gz" \
  -F "flair=@/path/to/flair.nii.gz"
```

Response (`202 Accepted`):

```json
{
  "job_id": "abc123...",
  "case_name": "BraTS2021_00063",
  "status": "queued",
  "message": "Segmentation job queued."
}
```

Poll until `status` is `completed`:

```bash
curl "http://localhost:8000/api/v1/jobs/{job_id}"
```

Download the label map:

```bash
curl -OJ "http://localhost:8000/api/v1/jobs/{job_id}/files/segmentation.nii.gz"
```

### Output files

| File | Description |
|------|-------------|
| `segmentation.nii.gz` | Final uint8 label volume |
| `whole_tumour_probability.nii.gz` | WT probability map |
| `necrosis_probability.nii.gz` | Part 1 probability |
| `edema_probability.nii.gz` | Part 2 probability |
| `enhancing_probability.nii.gz` | Part 4 probability |
| `summary.json` | Voxel counts and fusion metadata |

## Notes

- Models and support pools load on the first job.
- Jobs run in a single-worker thread pool to avoid GPU contention.
- Job metadata is persisted in SQLite (`db_path` in config, default `webapp/storage/jobs.db`).
- Job artifacts (NIfTI outputs) are stored under `webapp/storage/jobs/{job_id}/`.
- Jobs stuck in `queued` or `running` when the server restarts are marked `failed`.
