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
| `API_INTERNAL_URL` | Uvicorn URL on the **same machine** (e.g. `http://127.0.0.1:44033`). Used for SSR and Next.js API rewrites. **Required on VPS.** |
| `NEXT_PUBLIC_API_URL` | Optional public API URL for the browser. If unset, the browser uses same-origin paths (`/health`, `/api/v1/...`) proxied by Next.js. |

**VPS example** (`webapp/frontend/.env.local`):

```env
API_INTERNAL_URL=http://127.0.0.1:44033
```

After any change: `npm run build` then restart `npm start`.

CORS on the API must include your frontend origin in `webapp/config.yaml` (e.g. `http://193.194.91.134:4001`) if you set `NEXT_PUBLIC_API_URL` to the public API host.

## Build

```bash
npm run build
npm start
```
