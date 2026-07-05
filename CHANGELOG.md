# Changelog

All notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added — Data + ML pipeline
- New `pipeline/` package wired around the **Amazon Reviews 2023 — Electronics** dataset:
  - `loader.py` — streaming gzip JSONL reader (no full decompression, ~6 GB source)
  - `metadata.py` — streaming metadata parser + phone/laptop classifier + merger
  - `cleaning.py` — per-field missing/dedup/text policy
  - `features.py` — 12 engineered features (text length, time, price bucket,
    lexicon polarity)
  - `selection.py` — correlation prune + mutual information + chi² +
    RandomForest importance
  - `pipe.py` — end-to-end driver + reusable sklearn `ColumnTransformer`
  - `eda.py` — 8-section EDA with charts written to `data/processed/eda_charts/`
- New `pipeline/models/` package — 8 classifiers + regressors trained on the
  Amazon Electronics reviews:
  - `split.py` — stratified 70/15/15, cached indices for reproducibility
  - `tabular.py` — LogReg, RandomForest, HistGradientBoosting baselines
  - `text.py` — TF-IDF (1-2 grams) + LR (winning binary model, F1 0.945)
  - `hybrid.py` — sparse hstack of TF-IDF + OHE tabular feeding one LR head
  - `multiclass.py` — multinomial, ordinal (Frank & Hall), regression-then-round
  - `calibration.py` — sigmoid + isotonic with reliability diagrams,
    ECE dropped 0.068 → 0.010
  - `tune.py` — Optuna search on text + HGB (30 trials each)
  - `transformer.py` — DistilBERT zero-shot (SST-2) and CPU fine-tune paths
  - `compare.py` + `final_report.py` — leaderboard + ROC/PR plots
  - `predict.py` — CLI + Python API for inference (`pipeline.models.predict --demo`)
- New `pipeline/monitoring/drift.py` — PSI for numerics, chi² for categoricals,
  performance drift vs reference window, stable/warn/alert verdict.
- New backend route `POST /api/sentiment/{score, score/batch}` + `GET /api/sentiment/model`
  ([backend/api/sentiment_router.py](backend/api/sentiment_router.py)), 7 tests.
- New backend tests for drift + ordinal LR (18 tests total).

### Added — Infra (previous round)
- API versioning: `/api/v1/*` is now an alias for the current `/api/*` routes.
  When v2 ships, v1 will be frozen at this contract.
- Prometheus `/metrics` endpoint (`prometheus-fastapi-instrumentator`).
- Optional Sentry integration — set `SENTRY_DSN` to enable.
- Structured JSON logging — set `LOG_FORMAT=json`.
- Redis-backed rate limiter (`RATE_LIMIT_BACKEND=redis`) for multi-worker uvicorn.
- Per-agent timeouts in the LangGraph workflow (discovery 30s, financial 20s,
  pathfinder 20s, recommender 25s, explainer 35s).
- Request body size limit middleware (`MAX_REQUEST_BODY_BYTES`, default 10 MB).
- Production Dockerfile for the frontend (`Dockerfile.frontend`, standalone
  `next start`) + `docker-compose.prod.yml` overlay.
- Frontend CI workflow (lint, type-check, test, build).
- Security workflow with `npm audit`, `pip-audit`, and CodeQL.
- Dependabot config for npm, pip, docker, and github-actions.
- Qdrant snapshot backup script + scheduled GitHub workflow.
- React Testing Library + Vitest setup with 27 frontend tests.
- 20 new pytest tests covering middlewares and Agent 3 wiring.

### Changed
- `tsconfig.json` is now `strict: true` (was `false`). Five surfaced type
  errors fixed.
- `next.config.mjs` rewritten: `output: "standalone"`, security headers,
  bundle analyzer hook, configurable backend host.
- FastAPI migrated from deprecated `on_event` to the `lifespan` async
  context manager. Shutdown now drains the agent thread pool and closes
  Redis + Qdrant pools.
- Auth token moved out of a module-scoped JS variable into the Zustand
  auth store, persisted to `sessionStorage` (was lost on refresh).
- Pydantic v1 idioms migrated to v2 (`@validator` → `@field_validator`,
  `min_items`/`max_items` → `min_length`/`max_length`, `class Config`
  → `model_config = SettingsConfigDict(...)`).
- Qdrant point IDs are now SHA-1 derived (was Python `hash()` — randomized
  per process, caused duplicates across restarts).
- Thompson Sampling state is persisted to Redis (read-through on
  `get_params`, write-through on `update_params`).
- Agent 3 RAGAS + Collaborative Filtering stubs replaced with real
  implementations.
- LangGraph `thread_id` is now per-user (was hardcoded `"default"` —
  cross-user state pollution).
- CORS auto-disables credentials when origins is `*`, per spec.
- Docker Compose: Qdrant healthcheck switched to HTTP `/readyz` polling;
  Redis honours `REDIS_PASSWORD`; both report on `service_healthy`.

### Fixed
- Duplicate `/api/cache/stats` route registration that produced a
  FastAPI OpenAPI warning on import.
- Dead `"Python 3.14 compatibility issue"` error string in the health
  endpoint and startup logs (venv is 3.11).
- `RequestSizeLimitMiddleware` ordering — now also exempts `/metrics`.
- Pydantic Settings class-based `Config` deprecated style → `model_config`.
- Agent 2 financial file had 1,363 consecutive blank lines (file corruption)
  — now 390 lines total.
