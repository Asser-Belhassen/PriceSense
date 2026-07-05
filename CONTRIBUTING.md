# Contributing

Thanks for your interest in improving FinCommerce Engine.

## Project layout

```
/                Next.js 16 (App Router) + Tailwind 3 + Zustand frontend
/backend         FastAPI + LangGraph multi-agent pipeline
/ml              Thin shims that re-export from /backend for legacy imports
/tests           Vitest tests (utils, api, store, components)
/.github         Workflows + Dependabot
```

The backend lives at `backend/` and is a self-contained FastAPI app. The
frontend lives at the repo root.

## Local setup

### Backend
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
# Optional: pip install prometheus-fastapi-instrumentator sentry-sdk python-json-logger
cp .env.example .env
docker compose up -d qdrant redis
python -m uvicorn main:app --reload --app-dir backend
```

### Frontend
```powershell
npm install --legacy-peer-deps
npm run dev
```
`npm install` requires `--legacy-peer-deps` because `react-day-picker@8` pins
`date-fns@<4` while the rest of the app uses `date-fns@4`. The runtime works
correctly; the peer mismatch is only a packaging concern.

### Full stack via Docker
```powershell
docker compose up -d                                # dev
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d  # prod
```

## Running checks before pushing

```powershell
npx tsc --noEmit            # type-check
npm run lint                # ESLint
npm test                    # Vitest
npm run build               # Next.js build
python -m pytest -q         # backend tests
```

Note: the backend has 165+ pre-existing tests; some require Qdrant/Redis
running locally. Mark integration-only tests with `pytest.mark.integration`
so contributors can scope to unit-only via `pytest -m "not integration"`.

## Pre-commit expectations

- TypeScript must compile under `strict: true`. No `any` without a clear reason.
- Python should not raise `DeprecationWarning` on the active path — we have
  a clean `pip install` against Python 3.11.
- Tests run with `pytest` discovered via the `pyproject.toml` config; please
  use `@pytest.mark.unit` / `@pytest.mark.integration` markers.
- Do **not** check in `.env`, only `.env.example`.
- For frontend changes that affect bundle size, run `npm run analyze` and
  link the report in your PR description.

## Commit + PR conventions

- Conventional commits (`feat:`, `fix:`, `chore:`, `docs:`, `test:`,
  `refactor:`, `perf:`, `ci:`).
- One logical change per PR. Big refactors should be staged.
- PR description must include:
  - What changed and why
  - How you verified it (tests added/run, screenshots for UI)
  - Any follow-ups deferred (link to issue)

## Security disclosures

See [SECURITY.md](SECURITY.md).

## Architecture decisions

When introducing a non-obvious design choice (new dependency, new persistence
backend, new external service), add a one-page ADR in `docs/adr/NNNN-<slug>.md`
following the format in [ARCHITECTURE.md](ARCHITECTURE.md).
