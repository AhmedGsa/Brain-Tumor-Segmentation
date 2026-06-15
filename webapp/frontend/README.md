# UniverSeg Clinical — Next.js frontend

Medical-oriented web UI for the UniverSeg brain tumour segmentation API.

Built with **Next.js 16**, **Tailwind CSS v4**, and **shadcn/ui**.

## Prerequisites

- Node.js 20+
- FastAPI backend running (see `../README.md`)

## Setup

```bash
cd webapp/frontend
cp .env.local.example .env.local   # or edit .env.local
npm install
```

## Run

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

Start the API in another terminal:

```bash
cd webapp
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Pages

| Route | Description |
|-------|-------------|
| `/` | Dashboard — API status, stats, recent jobs |
| `/new` | Upload T1, T2, T1ce, FLAIR + case name |
| `/jobs` | Full jobs list with auto-refresh |
| `/jobs/[id]` | Job detail, progress polling, downloads |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | FastAPI base URL |

CORS on the API must include `http://localhost:3000` (already set in `webapp/config.yaml`).

## Build

```bash
npm run build
npm start
```
