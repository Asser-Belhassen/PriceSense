# Architecture

## High-level flow

```
client (Next.js)
   │ POST /api/search
   ▼
FastAPI (backend/main.py)
   │ check Redis cache → hit returns immediately
   │ miss → run complexity router (FAST / SMART / DEEP)
   ▼
LangGraph workflow (backend/orchestration/workflow.py)
   │
   ▼
┌────────────────────────────────────────────────────────────────┐
│ Agent 1: Discovery        (agent1_discovery.py)                │
│   text + optional image → 512-d CLIP embedding                 │
│   Qdrant query_points (native ANN, cosine)                     │
│   → candidate_products (top_k=50)                              │
├────────────────────────────────────────────────────────────────┤
│ Agent 2: Financial        (agent2_financial.py)                │
│   DTI / PTI / disposable-income gates                          │
│   RAG over financial_kb (Qdrant)                               │
│   → affordable_products, all_unaffordable                      │
├────────────────────────────────────────────────────────────────┤
│ Agent 2.5: PathFinder     (CONDITIONAL — only if all blocked)  │
│   savings / financing / cheaper-cluster paths                  │
│   → alternative_paths, updated affordable_products             │
├────────────────────────────────────────────────────────────────┤
│ Agent 3: Recommender      (agent3_recommender.py)              │
│   composite score (locked weights, sum = 1.0):                 │
│     0.4 thompson + 0.3 financial + 0.2 ragas + 0.1 collab      │
│   ε-greedy diversity bonus (positions 8-10)                    │
│   cluster alternatives via cluster_id                          │
│   → top-10 recommendations                                     │
├────────────────────────────────────────────────────────────────┤
│ Agent 4: Explainer        (agent4_explainer.py)                │
│   Gemini 2.5 Flash, top-3 with full LLM text                   │
│   template fallback for ranks 4-10                             │
│   → recommendations with explanation objects                   │
└────────────────────────────────────────────────────────────────┘
   │
   ▼
SearchResponse → cache in Redis (1h TTL) → client
```

## Score contract

All component scores are normalized to `[0.0, 1.0]` before weighting. The composite is then scaled to `[0, 100]` for display and API response (`RecommendationResponse.final_score` is constrained to `ge=0.0, le=100.0`).

| Component     | Weight | Source                                                                 |
|---------------|--------|------------------------------------------------------------------------|
| thompson      | 0.40   | `ml/thompson_sampling.py` — Beta(α, β) sample, Redis-persisted         |
| financial     | 0.30   | `agents/agent2_financial.py` — affordability score                     |
| ragas         | 0.20   | query–product CLIP cosine similarity (from Qdrant search)              |
| collaborative | 0.10   | `collaborative_filtering.py` — neighborhood score over user vectors    |

Diversity (`diversity_bonus`) is applied **after** the composite, only to positions 8–10, and is not part of the locked weights.

## Persistence

| Store  | What                                                                            |
|--------|----------------------------------------------------------------------------------|
| Qdrant | 4 collections — `products`, `users`, `financial_kb`, `transactions` (512-d CLIP) |
| Redis  | Search cache (`search:*`), Thompson params (`thompson:*` JSON), counters         |

Point IDs are derived deterministically via SHA-1 (`_stable_point_id` in `backend/core/qdrant_client.py`). Python's built-in `hash()` is process-randomized, which would cause the same logical record to receive different IDs across restarts.

## Thompson Sampling persistence

`ThompsonSamplingEngine` (`backend/ml/thompson_sampling.py`):

- `get_params(product_id)` reads from in-memory store; on miss, hydrates from Redis via `redis_manager.get_thompson_params` before falling back to fresh priors.
- `update_params(product_id, action)` writes through to Redis under the same lock-free pattern (snapshot inside the lock, persist outside).
- Sidecar key `thompson_interactions:{product_id}` preserves the counter that the JSON blob doesn't carry.
- Redis outage degrades silently to in-memory mode.

## LangGraph state isolation

`run_recommendation_pipeline` derives `thread_id = "user:{user_id}"` from the supplied profile, so concurrent users do not share the MemorySaver checkpoint. Anonymous calls fall through to `"user:anon"`.

## CORS

`backend/core/config.py` exposes `cors_origins` (comma-separated). `main.py` applies a safety check: if origins resolve to `["*"]`, credentials are forcibly disabled to match the CORS spec.

## Frontend

- Next.js 16 App Router, React 19, Tailwind v3
- `app/layout.tsx` wraps the tree in `ThemeProvider` (next-themes, class-based, system default)
- `app/loading.tsx`, `app/error.tsx`, `app/not-found.tsx` are mounted at the root
- API client in `lib/api.ts` exports namespaced clients: `authApi`, `profileApi`, `searchApi`, `traceApi`, `healthApi`, `interactionApi`
- State via Zustand (`lib/store.ts`)

## Data + ML pipeline (`pipeline/`)

A second pipeline lives alongside the agent stack — a data-science workflow
over the Amazon Reviews 2023 (Electronics) dataset that trains a sentiment
classifier exposed via the `/api/sentiment/*` routes. Independent from the
agent flow, but reuses the same FastAPI app and observability stack.

```
C:\Users\asser\Electronics.jsonl.gz   (~6 GB compressed reviews)
C:\Users\asser\meta_Electronics.jsonl.gz   (~111 MB product metadata)
        │
        ▼
pipeline.loader.iter_records / sample_reviews       (streaming gzip → dicts)
        │
        ▼
pipeline.metadata.build_metadata_index              (filter phones + laptops)
        │
        ▼
pipeline.metadata.merge_reviews_with_meta           (reviews ⨝ meta on parent_asin)
        │
        ▼
pipeline.cleaning.clean                             (dedup, null policy, text norm)
        │
        ▼
pipeline.features.engineer                          (12 engineered cols)
        │
        ▼
pipeline.selection                                  (MI + chi² + RF importance)
        │
        ▼
data/processed/final_dataset.parquet                (modelling-ready)
        │
        ▼
pipeline.models.{split, tabular, text, hybrid, multiclass, calibration, tune, transformer}
        │
        ▼
pipeline.models.compare → data/models/best_model.joblib
        │
        ▼
FastAPI `/api/sentiment/*`  ←  pipeline.models.predict.score()
```

Drift monitoring: `pipeline.monitoring.drift.report(reference, current)` returns
a stable/warn/alert verdict from PSI (numerics), chi² (categoricals), and
classifier F1 delta on a held-out window.

## Testing

- **Backend:** pytest discovers from `backend/tests` only (`backend/scripts/` is excluded — those are runner scripts that `exit(0)` at import time). Markers: `unit`, `integration`, `e2e`, `slow`. 200+ tests currently collected (incl. drift, sentiment endpoint, auth cookies, admin role gate).
- **Frontend:** Vitest with jsdom environment, axe-core for accessibility, jest-dom matchers. 30 tests across `tests/` covering utils, api client, store, components, a11y.
- **ML pipeline:** unit tests for `OrdinalLR` and drift helpers; integration tests for the sentiment endpoint that exercise the live joblib artifact.

## Known degradation modes

| Situation                       | Behavior                                                                  |
|---------------------------------|---------------------------------------------------------------------------|
| Redis unreachable               | Thompson degrades to in-memory; cache silently misses                     |
| Qdrant empty (cold start)       | Collaborative score returns neutral 50.0; RAGAS falls back to 50.0        |
| User has no profile             | LangGraph thread `user:anon`; collaborative context disabled              |
| Gemini quota / outage           | Agent 4 falls back to templated explanations for top-3                    |
| CORS misconfigured as wildcard  | Credentials auto-disabled; non-credentialed requests still work            |
