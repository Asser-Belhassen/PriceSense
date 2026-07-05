# Installation Guide — FinCommerce Engine

> The original `INSTALLATION.md` referenced Python 3.14 and a Streamlit
> frontend that no longer exists. This is the current, accurate guide.

---

## Prerequisites

| Tool             | Version | How to verify             |
|------------------|---------|---------------------------|
| Python           | **3.11** (3.10/3.12 also work) | `python --version`        |
| Node.js          | 20.x LTS | `node --version`           |
| npm              | 10+     | `npm --version`           |
| Docker Desktop   | 24+     | `docker --version`        |

> The repo's `.venv` is Python 3.11.9. CLIP + Torch are heavy — if you only
> need the frontend, skip the backend venv.

Optional but recommended:
- `Make` or `just` for task running
- VS Code with Pylance + ESLint extensions

---

## 1. Clone & enter

```powershell
git clone <repo-url> Brain.exe-crashed-main
cd Brain.exe-crashed-main
```

## 2. Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# Optional: observability stack (Prometheus + structured JSON logs + Sentry)
pip install prometheus-fastapi-instrumentator sentry-sdk python-json-logger
```

Copy and edit env:
```powershell
copy .env.example .env
# Open .env in your editor and at minimum set GOOGLE_API_KEY
```

## 3. Infrastructure (Qdrant + Redis)

```powershell
docker compose up -d qdrant redis
# Verify
docker ps
# qdrant should be on :6333, redis on :6379
```

Seed the vector DB and Thompson Sampling priors (optional, for fresh DBs):
```powershell
.\.venv\Scripts\python.exe backend\scripts\init_db.py
.\.venv\Scripts\python.exe backend\scripts\initialize_thompson.py
```

## 4. Run the backend (dev mode)

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --app-dir backend --host 0.0.0.0 --port 8000
```

Visit:
- API docs:    http://localhost:8000/api/docs
- Health:      http://localhost:8000/api/health
- Metrics:     http://localhost:8000/metrics

## 5. Frontend

```powershell
npm install --legacy-peer-deps
npm run dev
```
- App:         http://localhost:3000

> `--legacy-peer-deps` is required because `react-day-picker@8` declares an
> incompatible peer on `date-fns@<4` while the rest of the project uses
> `date-fns@4`. Runtime is unaffected.

## 6. Or run everything with Docker

```powershell
# Dev (HMR frontend, source-mounted backend)
docker compose up -d

# Production (standalone Next.js build, JSON logs, redis-backed rate limit)
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

---

## Running checks

```powershell
# Frontend
npx tsc --noEmit
npm run lint
npm test
npm run build

# Backend
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -q -m "not integration"   # unit-only
```

## Troubleshooting

- **`pnpm: command not found`** — this project uses `npm`. There's a
  vestigial `pnpm-lock.yaml`; ignore it.
- **`ImportError: cannot import name 'redis_client'`** — fixed in the
  current main. Pull latest and `pip install -r backend/requirements.txt`.
- **`pnpm build` failures** — use `npm run build` instead. The repo no
  longer maintains a `pnpm` build path.
- **Qdrant healthcheck flapping** — make sure you're on the current
  `docker-compose.yml`. The HTTP `/readyz` healthcheck replaced an older
  `/dev/tcp` check that didn't work in the official image.
- **Rate-limited during local testing** — set `RATE_LIMIT_ENABLED=false`
  in `.env`.
