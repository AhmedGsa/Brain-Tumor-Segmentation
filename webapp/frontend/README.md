# UniverSeg Clinical — Next.js frontend

Medical-oriented web UI for the UniverSeg brain tumour segmentation API.

Built with **Next.js 16**, **Tailwind CSS v4**, and **shadcn/ui**.

## Prerequisites

- Node.js 20+
- FastAPI backend running (see `../README.md`)

## Setup

```bash
cd webapp/frontend
cp .env.local.example .env.local
npm install
```

## Run (development)

```bash
npm run dev
```

Open [http://localhost:4001](http://localhost:4001).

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

| Variable | Description |
|----------|-------------|
| `NEXT_PUBLIC_API_URL` | API base URL for browser and server (e.g. `http://127.0.0.1:8000`) |

**VPS example** (`webapp/frontend/.env.local`):

```env
NEXT_PUBLIC_API_URL=http://193.194.91.134:44033
```

After any change: `npm run build` then restart `npm start`.

Add your frontend origin to `webapp/config.yaml` → `cors_origins` (e.g. `http://193.194.91.134:44034`).

## Build

```bash
npm run build
npm start
```

Production deployment: [../docs/deployment.md](../docs/deployment.md).
