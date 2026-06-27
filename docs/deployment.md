# Deployment architecture

Production deployment used during the PFE (VPS `diag2`, public IP `193.194.91.134`).

---

## Overview

```
┌─────────────────────────────────────────────────────────────┐
│  VPS (Linux)                                                │
│                                                             │
│  ┌──────────────────┐         ┌──────────────────────────┐ │
│  │ Next.js frontend │  HTTP   │ FastAPI API              │ │
│  │ port 44034       │ ──────► │ port 44033               │ │
│  │ (tmux session)   │  CORS   │ (tmux session)           │ │
│  └──────────────────┘         └───────────┬──────────────┘ │
│                                          │                  │
│                          ┌───────────────┼───────────────┐  │
│                          ▼               ▼               ▼  │
│                    SQLite DB      job artifacts    GPU pipeline│
│                    jobs.db        storage/jobs/    + checkpoints│
└─────────────────────────────────────────────────────────────┘
```

---

## Services

| Service | Stack | Dev port | Prod port | Process |
|---------|-------|----------|-----------|---------|
| API | FastAPI + uvicorn | 8000 | 44033 | `uvicorn app.main:app --host 0.0.0.0 --port 44033` |
| Frontend | Next.js 16 | 4001 | 44034 | `npm run build && next start -p 44034` |

Both run in **tmux** sessions (no systemd — limited sudo on VPS).

**Project path on VPS:**
`~/storage/PFE-Prediction-Medical-Glioblastoma/Brain-Tumor-Segmentation/`

---

## Network

| From | To | Mechanism |
|------|-----|-----------|
| Browser | Frontend `:44034` | Direct HTTP |
| Browser | API `:44033` | `fetch()` via `NEXT_PUBLIC_API_URL` |
| API | SQLite / disk / GPU | Local |

**CORS:** frontend origin must be listed in `webapp/config.yaml` → `cors_origins`.

**Frontend env** (`webapp/frontend/.env.local`):
```env
NEXT_PUBLIC_API_URL=http://193.194.91.134:44033
```
Rebuild after changes: `npm run build`.

**API secrets:** `HF_TOKEN` env var for MedSigLIP (not in committed config).

---

## Data stores

| Store | Path | Purpose |
|-------|------|---------|
| SQLite | `webapp/storage/jobs.db` | Job metadata, status, progress |
| Filesystem | `webapp/storage/jobs/{job_id}/` | Input copies, output NIfTIs, summary JSON |
| Model weights | `checkpoints/universeg_v1_nf64_ss64_STA.pt` | UniverSeg checkpoint |
| Support slices | `data/slices_{modality}/` | Few-shot support pool |

---

## Deploy workflow

```bash
git pull
pip install -r requirements.txt -r webapp/requirements.txt   # if deps changed
cd webapp/frontend && npm install && npm run build
# restart API + frontend in tmux
```

---

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Model readiness |
| POST | `/api/v1/segment` | Upload 4 NIfTIs, queue job |
| GET | `/api/v1/jobs` | List jobs |
| GET | `/api/v1/jobs/{id}` | Job detail |
| GET | `/api/v1/jobs/{id}/files/{name}` | Download output |

---

## Security notes (current state)

- HTTP only (no TLS termination)
- No reverse proxy (nginx/caddy)
- API and frontend exposed on public ports
- Upload limit: 512 MB (`upload_max_mb` in config)

Recommended improvements for production: HTTPS reverse proxy, auth, rate limiting, move artifacts to object storage.

---

## Source control

- **GitHub:** monorepo with notebooks, configs, webapp, and (historically) large result NIfTIs.
- **Not in git:** `data/`, runtime job outputs, `node_modules/`, `.env` files.
