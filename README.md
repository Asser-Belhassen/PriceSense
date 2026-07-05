# FinCommerce Engine

Multi-agent AI recommendation system for e-commerce. Combines CLIP multimodal search, financial affordability analysis, Thompson Sampling, collaborative filtering, and LLM-generated explanations behind a single FastAPI surface, with a Next.js 16 (App Router) frontend.

## Stack

- **Backend:** FastAPI, LangGraph orchestration, Pydantic v2, Python 3.11
- **Vector DB:** Qdrant 1.13.6 (CLIP ViT-B/32 embeddings, 512-dim, cosine)
- **Cache + RL state:** Redis 7.2
- **LLM:** Google Gemini 2.5 Flash (Agent 4 explanations)
- **Frontend:** Next.js 16, React 19, Tailwind v3, shadcn/ui, Zustand
- **Tests:** pytest (backend), Vitest (frontend)

## Repository layout

```
backend/
  agents/          # 5 LangGraph agents (discovery, financial, pathfinder, recommender, explainer)
  api/             # auth_router, admin_router, sentiment_router (cookie sessions, role-gated)
  core/            # qdrant_client, redis_client, embeddings, config, observability, auth_cookies, secrets
  ml/              # thompson_sampling, complexity_estimator
  models/          # Pydantic schemas + AgentState
  orchestration/   # LangGraph workflow wiring
  tools/           # MCP tool abstractions
  tests/           # pytest suite (200+ tests)
  main.py          # FastAPI app

pipeline/          # Amazon Reviews 2023 — Electronics data + ML pipeline
  loader.py        # streaming gzip JSONL reader (no full decompression)
  metadata.py      # metadata stream + phone/laptop classifier
  cleaning.py      # missing/dedup/text policy
  features.py      # 12 engineered features
  selection.py     # MI + chi² + RF importance feature selection
  pipe.py          # end-to-end driver + sklearn ColumnTransformer
  eda.py           # 8-section EDA with chart output
  monitoring/      # drift.py — PSI + chi² + perf drift, stable/warn/alert
  models/          # split, tabular, text, hybrid, multiclass, calibration,
                   # tune (Optuna), transformer (DistilBERT), compare, final_report,
                   # predict (CLI + Python API)

app/               # Next.js App Router pages (incl. /admin)
components/        # React components (ui/, landing/, results/, theme-provider)
lib/               # store (Zustand + sessionStorage auth), api client, utils
messages/          # i18n catalogues (en.json, fr.json)
i18n/              # next-intl config + locale resolver
data/
  raw/             # Source data (gitignored)
  processed/       # Pipeline outputs (parquet)
  models/          # Trained model artifacts + reports
docker-compose.yml         # qdrant + redis + backend + frontend (dev)
docker-compose.prod.yml    # standalone Next.js + JSON logs + Redis rate limit
```

## Quick start

### 1. Prerequisites

- Docker Desktop
- Node 22+ and npm
- Python 3.11 (the venv lives at `./.venv`)

### 2. Environment

Copy the example and fill in keys:

```sh
cp .env.example .env
# At minimum, set:
#   GOOGLE_API_KEY=...          # for Agent 4 (Gemini)
#   REDIS_PASSWORD=...          # optional; recommended for shared deployments
#   QDRANT_API_KEY=...          # optional
#   CORS_ORIGINS=http://localhost:3000
```

### 3. Bring up the stack

```sh
docker compose up -d
# Services:
#   - Qdrant   http://localhost:6333
#   - Redis    localhost:6379
#   - Backend  http://localhost:8000 (docs at /api/docs)
#   - Frontend http://localhost:3000
```

### 4. Health check

```sh
curl http://localhost:8000/api/health
```

All 8 services (qdrant, redis, langgraph_workflow, agent1..4, agent2_5) should report `healthy`.

## Local dev (without Docker)

### Backend

```sh
./.venv/Scripts/activate          # Windows
source .venv/bin/activate         # macOS/Linux
cd backend
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```sh
npm install --legacy-peer-deps
npm run dev
```

## Data + ML pipeline (Amazon Reviews 2023 — Electronics)

This repo includes a self-contained data + ML pipeline for the Amazon
Reviews 2023 Electronics category, focused on phones and laptops. It
streams the ~6 GB compressed JSONL source without ever materialising it
to disk, builds a phone/laptop metadata index, runs EDA, engineers
features, trains 8 classifiers + 3 ordinal models, and exposes the
winner via a FastAPI endpoint.

### Inputs (provide these locally)

- `C:\Users\asser\Electronics.jsonl.gz` — review records
- `C:\Users\asser\meta_Electronics.jsonl.gz` — product metadata

### Run the pipeline (end-to-end)

```sh
# 1. Build the merged sample (~3 min for 500K reviews → 16K phone/laptop matches)
python -m pipeline.pipe

# 2. Generate the EDA report + charts
python -m pipeline.eda

# 3. Feature selection (writes feature_decisions.json + FEATURE_SELECTION.md)
python -m pipeline.selection

# 4. Train + score every model family
python -m pipeline.models.split
python -m pipeline.models.tabular        # LogReg, RF, HistGradientBoosting
python -m pipeline.models.text           # TF-IDF + LR
python -m pipeline.models.hybrid         # text ⨝ tabular
python -m pipeline.models.multiclass     # 5-class + ordinal
python -m pipeline.models.calibration    # Platt + isotonic
python -m pipeline.models.tune           # Optuna search
python -m pipeline.models.transformer    # DistilBERT zero-shot + fine-tune

# 5. Comparison + best model selection + report
python -m pipeline.models.compare
python -m pipeline.models.final_report

# 6. Inference
python -m pipeline.models.predict --demo
python -m pipeline.models.predict "this phone is incredible, lasts all day"

# 7. Drift monitoring
python -m pipeline.monitoring.drift
```

### Pipeline outputs

- `data/processed/final_dataset.parquet` — modelling-ready DataFrame
- `data/processed/EDA_FINDINGS.md` + `eda_charts/*.png`
- `data/processed/FEATURE_SELECTION.md` + `feature_decisions.json`
- `data/models/FINAL_REPORT.md` + `leaderboard.png`
- `data/models/best_model.joblib` — current winner (DistilBERT fine-tuned)
- `data/monitoring/drift_report.json`

### Current leaderboard (test F1, n=2,421)

| Model | F1 | ROC-AUC |
|---|---|---|
| DistilBERT fine-tuned | 0.9475 | 0.9657 |
| TF-IDF + LR (tuned) | 0.9455 | 0.9525 |
| TF-IDF + LR (baseline) | 0.9449 | 0.9531 |
| Hybrid (text + tabular) | 0.9421 | 0.9494 |
| DistilBERT zero-shot (SST-2) | 0.9039 | 0.9294 |
| HistGradientBoosting | 0.9007 | 0.8030 |
| Random Forest | 0.8641 | 0.7936 |
| Logistic Regression | 0.8046 | 0.7850 |

## Tests

### Backend

```sh
./.venv/Scripts/python.exe -m pytest          # full suite (165 tests)
./.venv/Scripts/python.exe -m pytest -m unit  # unit only
```

Markers: `unit`, `integration` (needs Qdrant + Redis), `e2e` (full pipeline), `slow`.

### Frontend

```sh
npm test           # one-shot
npm run test:watch # watch mode
```

### Frontend build

```sh
npm run build
```

## Endpoints

| Method | Path                                  | Purpose                                         |
|--------|---------------------------------------|-------------------------------------------------|
| POST   | `/api/search`                         | Main recommendation pipeline                    |
| POST   | `/api/feedback/action`                | Thompson Sampling signal (view, click, buy, …)  |
| GET    | `/api/health`                         | Service + agent health                          |
| GET    | `/api/cache/stats`                    | Redis cache statistics                          |
| GET    | `/api/docs`                           | Swagger UI                                      |
| GET    | `/metrics`                            | Prometheus metrics                              |
| POST   | `/api/auth/{login,logout,register}`   | httpOnly cookie sessions                        |
| GET    | `/api/auth/me`                        | Current user from cookie                        |
| GET    | `/api/admin/stats`                    | Operational counters (admin role only)          |
| POST   | `/api/sentiment/score`                | Single review → {label, proba_positive}         |
| POST   | `/api/sentiment/score/batch`          | Batch scoring (up to 500/req)                   |
| GET    | `/api/sentiment/model`                | Currently-loaded model + metrics                |

All routes also reachable under `/api/v1/...` as the stable version alias.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the agent pipeline, score contract, and data flow.

## Configuration

All settings live in [backend/core/config.py](backend/core/config.py) and load from `.env`. Notable knobs:

- `LLM_MODEL` (default `gemini-2.5-flash`)
- `THOMPSON_ALPHA_INIT` / `THOMPSON_BETA_INIT` (Beta prior)
- `CORS_ORIGINS` (comma-separated; wildcard `*` auto-disables credentials)
- `REDIS_PASSWORD`, `QDRANT_API_KEY` (auth)
- `COMPLEXITY_THRESHOLD_FAST` / `_SMART` (router cutoffs)
- `SEARCH_TOP_K`, `FINAL_RECOMMENDATIONS`

## License

Internal project — no license declared.
