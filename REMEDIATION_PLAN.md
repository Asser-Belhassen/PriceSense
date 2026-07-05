# FinCommerce Engine — Remediation Plan

**Date:** 2025-02-17 (Updated with Runtime Validation Findings)  
**Based on:** [AUDIT_REPORT.md](AUDIT_REPORT.md) (80 issues, 34/100 readiness score)  
**Target:** Achieve production-ready status (≥80/100)  
**Estimated Total Effort:** 5–8 developer-days  

---

## Priority Framework

| Priority | Definition | Timeline | Criteria |
|---|---|---|---|
| **P0-ENV — ENVIRONMENT** | Missing pip packages, system won't even import | Day 0 (30 min) | ModuleNotFoundError on core dependencies |
| **P0 — BLOCKER** | System cannot start or crashes on first request | Day 1 | Runtime errors, ImportError, server won't boot |
| **P1 — CRITICAL** | Core feature broken or major data integrity issue | Days 1–2 | Data corruption, dead code that should be live, security holes |
| **P2 — HIGH** | Feature degraded, performance issue, or security gap | Days 2–4 | No persistence, scale mismatches, missing config |
| **P3 — MEDIUM** | Quality and maintainability improvements | Days 4–6 | Dead code cleanup, documentation, test infra |
| **P4 — LOW** | Polish and nice-to-have | Days 6–8 | Dark mode, 404 page, additional tests |

---

## Phase 0: Install Missing Dependencies (P0-ENV — 30 minutes)

**Goal:** All Python imports resolve. `pnpm build` succeeds. Runtime validation shows 100% import pass rate.

> **RUNTIME DISCOVERY:** The `.venv` is missing 7 critical pip packages. No backend code can run until these are installed. This phase was added after runtime import chain testing revealed `ModuleNotFoundError` on 4 of 26 checks (15% failure rate from missing packages alone).

### 0.1 Install Missing Python Packages — RUNTIME-001 through RUNTIME-006

**Time:** 10 minutes  

```powershell
# Activate venv
.\.venv\Scripts\Activate.ps1

# Install all missing packages
pip install fastapi uvicorn[standard] qdrant-client langgraph google-generativeai ragas datasets

# CLIP requires special install (OpenAI CLIP needs torch)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/openai/CLIP.git

# Verify all imports
cd backend
python -c "import fastapi; import uvicorn; import qdrant_client; import langgraph; print('All core imports OK')"
```

**Validation:** Re-run `python runtime_audit.py` — expect 26/26 PASS (100%).

### 0.2 Fix Frontend Build Error — FE-011

**File:** `components/results/product-card.tsx` line 22  
**Time:** 5 minutes  

```typescript
// BEFORE (broken):
import { api } from "@/lib/api"

// AFTER (fixed):
import { interactionApi } from "@/lib/api"

// Also fix line ~45:
// BEFORE:
await api.trackInteraction({ user_id, product_id, action })

// AFTER:
await interactionApi.track({ user_id, product_id, action })
```

**Validation:** `pnpm build` should succeed.

### 0.3 Start Docker Services

**Time:** 5 minutes  

```powershell
docker compose up -d
docker ps  # Verify qdrant and redis are running
```

---

## Phase 1: Make It Start (P0 — Day 1)

**Goal:** Server boots, accepts a search request, returns results without crashing.

### 1.1 Fix Import Error in main.py — API-001

**File:** `backend/main.py` ~L35-40  
**Time:** 5 minutes  

```python
# BEFORE (broken):
from core.redis_client import redis_client

# AFTER (fixed):
from core.redis_client import redis_manager
```

Then update all references from `redis_client` to `redis_manager` throughout the file.

---

### 1.2 Fix Method Name in main.py — API-002

**File:** `backend/main.py`, feedback endpoint  
**Time:** 5 minutes  

```python
# BEFORE (broken):
qdrant_manager.store_transaction(...)

# AFTER (fixed):
qdrant_manager.log_transaction(...)
```

---

### 1.3 Fix Redis Type Conflict — INFRA-005

**File:** `backend/core/redis_client.py` L78-85 AND `backend/main.py` ~L1100  
**Time:** 30 minutes  

Choose ONE approach and apply consistently:

**Option A (Recommended): Use JSON strings everywhere**
```python
# redis_client.py — keep as-is (JSON string approach)
def set_thompson_params(self, key, params):
    self.client.set(key, json.dumps(params))

def get_thompson_params(self, key):
    data = self.client.get(key)
    return json.loads(data) if data else None

# main.py — fix feedback endpoint to use same approach
params = redis_manager.get_thompson_params(key)
params["alpha"] = params.get("alpha", 1.0) + reward
params["beta"] = params.get("beta", 1.0) + (1 - reward)
redis_manager.set_thompson_params(key, params)
```

---

### 1.4 Fix Agent 1 Brand Field — AGENT-001

**File:** `backend/agents/agent1_discovery.py` ~L180-210  
**Time:** 15 minutes  

**Option A (Quick fix): Make brand optional in schema**
```python
# backend/models/schemas.py
class Product(BaseModel):
    brand: str = "Unknown"  # was: brand: str (required)
```

**Option B (Better): Extract brand from product data**
```python
# agent1_discovery.py — in product construction
product = Product(
    id=raw_product.get("id"),
    name=raw_product.get("name"),
    brand=raw_product.get("brand", raw_product.get("manufacturer", "Unknown")),
    # ... rest of fields
)
```

---

### 1.5 Fix Agent 3 KeyError — AGENT-010

**File:** `backend/agents/agent3_recommender.py`  
**Time:** 15 minutes  

```python
# In _generate_explanation():
# BEFORE (broken):
collab = recommendation['collaborative_score']

# AFTER (fixed):
collab = recommendation.get('collaborative_score', 0.0)
```

---

### 1.6 Fix Score Scale Mismatch — AGENT-011, MODEL-002

**Files:** `backend/agents/agent3_recommender.py` + `backend/models/api_models.py`  
**Time:** 30 minutes  

**Option A (Recommended): Keep scores in 0–1.0 range**
```python
# agent3_recommender.py — remove the *100 multiplication
final_score = weighted_score  # already 0–1.0, don't multiply by 100
```

**Option B: Update API constraint**
```python
# api_models.py
final_score: float = Field(ge=0.0, le=100.0)  # was: le=1.0
```

---

### 1.7 Remove Duplicate Route — API-003

**File:** `backend/main.py`  
**Time:** 5 minutes  

Search for `/api/cache/stats` — remove the second duplicate registration.

---

### Phase 1 Verification

After all P0 fixes:
```bash
cd backend
python -c "from main import app; print('Import OK')"
# Should print "Import OK" without errors
```

---

## Phase 2: Make It Correct (P1 — Days 1–2)

**Goal:** Data integrity, core ML features wired in, security baseline.

### 2.1 Fix Qdrant Point ID Generation — INFRA-001

**File:** `backend/core/qdrant_client.py` L45-46  
**Time:** 30 minutes  

```python
import hashlib

def _generate_point_id(self, product_id: str) -> int:
    """Generate deterministic point ID from product_id."""
    hash_bytes = hashlib.md5(product_id.encode()).hexdigest()[:16]
    return int(hash_bytes, 16) & 0x7FFFFFFFFFFFFFFF  # 63-bit positive int
```

**Migration required:** After deploying this fix, re-run data loading scripts to regenerate all point IDs consistently.

---

### 2.2 Replace O(n) Search with Qdrant Native ANN — INFRA-002

**File:** `backend/core/qdrant_client.py` L89-120  
**Time:** 1 hour  

```python
def search_products(self, query_vector: list, limit: int = 10, filters: dict = None):
    """Use Qdrant's native ANN search instead of scroll + manual cosine."""
    search_result = self.client.search(
        collection_name="products",
        query_vector=query_vector,
        limit=limit,
        query_filter=self._build_filter(filters) if filters else None,
        score_threshold=0.3,  # minimum relevance
    )
    return [
        {
            "id": hit.id,
            "score": hit.score,
            "payload": hit.payload,
        }
        for hit in search_result
    ]
```

---

### 2.3 Wire RAGAS Evaluator into Agent 3 — AGENT-008, ML-003

**File:** `backend/agents/agent3_recommender.py`  
**Time:** 2 hours  

```python
# Add import at top:
from ragas_evaluator import RAGASEvaluator

# Initialize in __init__:
self.ragas_evaluator = RAGASEvaluator()

# Replace stub:
def _calculate_ragas_score(self, query, product, context):
    """Evaluate recommendation quality using RAGAS metrics."""
    result = self.ragas_evaluator.evaluate(
        query=query,
        answer=product.get("name", ""),
        context=context,
    )
    return result.get("overall_score", 0.5) * 100  # or keep in 0-1.0 scale
```

---

### 2.4 Wire Collaborative Filtering into Agent 3 — AGENT-009, ML-005

**File:** `backend/agents/agent3_recommender.py`  
**Time:** 2 hours  

```python
# Add import:
from collaborative_filtering import CollaborativeFilter

# Initialize:
self.collab_filter = CollaborativeFilter()

# Replace stub:
def _calculate_collaborative_score(self, user_id, product_id):
    """Score product based on similar users' behavior."""
    score = self.collab_filter.score_product(user_id, product_id)
    return score  # 0-1.0 range
```

Also add `collaborative_score` to the recommendation dict:
```python
recommendation["collaborative_score"] = self._calculate_collaborative_score(user_id, product_id)
```

---

### 2.5 Fix CORS Configuration — SEC-001, API-004

**File:** `backend/main.py`  
**Time:** 15 minutes  

```python
# BEFORE (broken):
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
)

# AFTER (fixed):
ALLOWED_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

---

### 2.6 Secure Redis — SEC-002, INFRA-015

**File:** `docker-compose.yml`  
**Time:** 30 minutes  

```yaml
redis:
  image: redis:7.2-alpine
  command: redis-server --requirepass ${REDIS_PASSWORD:-changeme}
  ports:
    - "6379:6379"
  healthcheck:
    test: ["CMD", "redis-cli", "-a", "${REDIS_PASSWORD:-changeme}", "ping"]
    interval: 10s
    timeout: 5s
    retries: 3
```

Update `backend/core/redis_client.py` to use password:
```python
self.client = redis.Redis(
    host=settings.redis_host,
    port=settings.redis_port,
    password=settings.redis_password,  # add to config.py Settings
    decode_responses=True,
)
```

---

### 2.7 Fix Dashboard TypeScript Errors — FE-001, FE-002

**File:** `lib/store.ts` and `app/dashboard/page.tsx`  
**Time:** 1 hour  

Add missing fields to store interfaces:
```typescript
// lib/store.ts
interface Profile {
  // ... existing fields ...
  credit_score?: number;           // ADD
  preferred_categories?: string[]; // ADD
}

interface FinancialAnalysisState {
  // ... existing fields ...
  emergency_fund_status?: string;    // ADD
  max_monthly_payment?: number;      // ADD
  financing_eligible?: boolean;      // ADD
}
```

Fix dashboard property references:
```typescript
// app/dashboard/page.tsx
// Change err.status → err.statusCode
// Change {search} → {search.query}
```

---

## Phase 3: Make It Robust (P2 — Days 2–4)

### 3.1 Add Thompson Sampling Persistence — ML-001

**File:** `backend/ml/thompson_sampling.py`  
**Time:** 2 hours  

```python
def _persist_params(self, product_id: str):
    """Persist current params to Redis."""
    params = self.arms[product_id]
    redis_manager.set_thompson_params(
        f"thompson:{product_id}",
        {"alpha": params.alpha, "beta": params.beta}
    )

def _load_params(self, product_id: str):
    """Load params from Redis on first access."""
    data = redis_manager.get_thompson_params(f"thompson:{product_id}")
    if data:
        self.arms[product_id] = BetaParams(alpha=data["alpha"], beta=data["beta"])
```

---

### 3.2 Lazy-Load CLIP Model — INFRA-011

**File:** `backend/core/embeddings.py`  
**Time:** 30 minutes  

```python
class MultimodalEmbedder:
    def __init__(self):
        self._model = None
        self._preprocess = None

    @property
    def model(self):
        if self._model is None:
            import clip
            self._model, self._preprocess = clip.load("ViT-B/32")
        return self._model

# Remove global singleton:
# clip_embedder = create_embedder()  # DELETE THIS LINE

# Replace with lazy singleton:
_embedder = None
def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = MultimodalEmbedder()
    return _embedder
```

---

### 3.3 Fix Workflow Thread ID — ORCH-001

**File:** `backend/orchestration/workflow.py`  
**Time:** 30 minutes  

```python
import uuid

async def run_pipeline(self, query, user_profile, **kwargs):
    thread_id = kwargs.get("thread_id", str(uuid.uuid4()))
    config = {"configurable": {"thread_id": thread_id}}
    result = await self.graph.ainvoke(initial_state, config)
    return result
```

---

### 3.4 Add Docker Health Checks — INFRA-014

**File:** `docker-compose.yml`  
**Time:** 30 minutes  

```yaml
qdrant:
  image: qdrant/qdrant:v1.12.1  # also upgrade from v1.7.4
  healthcheck:
    test: ["CMD", "curl", "-f", "http://localhost:6333/healthz"]
    interval: 10s
    timeout: 5s
    retries: 3

backend:
  healthcheck:
    test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
    interval: 15s
    timeout: 10s
    retries: 3
  depends_on:
    qdrant:
      condition: service_healthy
    redis:
      condition: service_healthy
```

---

### 3.5 Fix .env.example Model Mismatch — INFRA-008

**File:** `.env.example`  
**Time:** 5 minutes  

```bash
# BEFORE:
LLM_MODEL=gemini-1.5-flash

# AFTER:
LLM_MODEL=gemini-2.0-flash
```

---

### 3.6 Add Rate Limiting — SEC-005, API-006

**File:** `backend/main.py`  
**Time:** 1 hour  

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/api/v1/search")
@limiter.limit("30/minute")
async def search(request: Request, ...):
    ...
```

Add `slowapi` to `requirements.txt`.

---

### 3.7 Resolve Tailwind Version Conflict — FE-005

**File:** `package.json`  
**Time:** 15 minutes  

```bash
# Remove the conflicting v4 PostCSS plugin
pnpm remove @tailwindcss/postcss

# postcss.config.mjs already uses the correct v3 setup:
# export default { plugins: { tailwindcss: {}, autoprefixer: {} } }
```

---

## Phase 4: Make It Tested (P3 — Days 4–6)

### 4.1 Create pytest Configuration — TEST-001

**File:** Create `pyproject.toml`  
**Time:** 30 minutes  

```toml
[tool.pytest.ini_options]
testpaths = ["backend/tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
markers = [
    "unit: Unit tests (no external dependencies)",
    "integration: Requires running services",
    "e2e: End-to-end tests (requires full stack)",
]
addopts = "-v --tb=short -m 'not integration and not e2e'"
```

---

### 4.2 Mark Integration Tests — TEST-002

**Files:** All test files in `backend/tests/`  
**Time:** 1 hour  

Add marker decorators:
```python
import pytest

@pytest.mark.integration
class TestCacheIntegration:
    ...

@pytest.mark.e2e
class TestEndToEnd:
    ...
```

---

### 4.3 Add Frontend Testing Infrastructure — TEST-005, TEST-006, TEST-007

**Time:** 2 hours  

```bash
pnpm add -D vitest @testing-library/react @testing-library/jest-dom jsdom
```

Create `vitest.config.ts`:
```typescript
import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    setupFiles: './vitest.setup.ts',
    globals: true,
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, '.'),
    },
  },
})
```

Create starter test `components/ui/__tests__/button.test.tsx`:
```tsx
import { render, screen } from '@testing-library/react'
import { Button } from '../button'

describe('Button', () => {
  it('renders with text', () => {
    render(<Button>Click me</Button>)
    expect(screen.getByText('Click me')).toBeInTheDocument()
  })
})
```

---

### 4.4 Create Root README.md

**Time:** 1 hour  

Include: project overview, architecture diagram (text/mermaid), quickstart, API reference pointer, contributing guidelines, license.

---

### 4.5 Create ESLint Configuration — FE-009

**Time:** 30 minutes  

```bash
pnpm add -D eslint @eslint/js @typescript-eslint/parser @typescript-eslint/eslint-plugin
```

Create `eslint.config.mjs`.

---

### 4.6 Create next.config.ts — FE-007

**Time:** 30 minutes  

```typescript
import type { NextConfig } from 'next'

const nextConfig: NextConfig = {
  images: {
    remotePatterns: [
      { protocol: 'https', hostname: '**' },
    ],
  },
  async headers() {
    return [{
      source: '/:path*',
      headers: [
        { key: 'X-Frame-Options', value: 'DENY' },
        { key: 'X-Content-Type-Options', value: 'nosniff' },
        { key: 'Referrer-Policy', value: 'strict-origin-when-cross-origin' },
      ],
    }]
  },
}

export default nextConfig
```

---

## Phase 5: Make It Polished (P4 — Days 6–8)

### 5.1 Mount ThemeProvider for Dark Mode — FE-006

**File:** `app/layout.tsx`  
**Time:** 15 minutes  

```tsx
import { ThemeProvider } from 'next-themes'

export default function RootLayout({ children }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>
        <ThemeProvider attribute="class" defaultTheme="system" enableSystem>
          {children}
        </ThemeProvider>
      </body>
    </html>
  )
}
```

---

### 5.2 Create Custom 404 Page — FE-008

**File:** Create `app/not-found.tsx`  
**Time:** 30 minutes  

---

### 5.3 Add Loading States — FE-008

**Files:** Create `app/search/loading.tsx`, `app/results/loading.tsx`, `app/dashboard/loading.tsx`  
**Time:** 30 minutes per file  

---

### 5.4 Clean Agent 2 Blank Lines — AGENT-004

**File:** `backend/agents/agent2_financial.py`  
**Time:** 15 minutes  

Strip the ~1200 excessive blank lines.

---

### 5.5 Consolidate Duplicate Modules — ML-006, TEST-003

**Time:** 30 minutes  

- Remove `ml/collaborative_filtering.py` (keep `backend/collaborative_filtering.py`)
- Remove `ml/test_collaborative_filtering.py` (keep `backend/test_collaborative_filtering.py`)
- Update imports across the project

---

### 5.6 Fix Hardcoded Paths in Scripts — DEVOPS-001

**Files:** `backend/scripts/load_products_data.py`, `backend/scripts/load_hackathon_data.py`  
**Time:** 30 minutes  

```python
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--data-path", required=True, help="Path to data file")
args = parser.parse_args()
```

---

### 5.7 Add Token Persistence — FE-004

**File:** `lib/api.ts`  
**Time:** 1 hour  

Sync token with Zustand's persisted auth store:
```typescript
import { useAuthStore } from './store'

export function setAccessToken(token: string) {
  accessToken = token
  useAuthStore.getState().setToken(token)
}

// On module load, restore from persisted store:
const stored = useAuthStore.getState().token
if (stored) accessToken = stored
```

---

### 5.8 Add Missing UI Components

**Time:** 30 minutes  

Create `components/ui/tooltip.tsx` and `components/ui/toast.tsx` (using installed Radix/sonner deps).

---

### 5.9 Update PROJECT_TREE.txt

**Time:** 1 hour  

Rewrite to reflect actual project state (~60% complete, not 40%), correct file structure, remove references to nonexistent docs.

---

## Summary Timeline

| Day | Phase | Tasks | Issues Fixed |
|---|---|---|---|
| **Day 1 AM** | P0: Make It Start | 1.1–1.7 | API-001, API-002, INFRA-005, AGENT-001, AGENT-010, AGENT-011, MODEL-002, API-003 |
| **Day 1 PM** | P1: Data Integrity | 2.1–2.2 | INFRA-001, INFRA-002 |
| **Day 2** | P1: Core Features | 2.3–2.7 | AGENT-008, AGENT-009, ML-003, ML-005, SEC-001, SEC-002, FE-001, FE-002 |
| **Day 3** | P2: Robustness | 3.1–3.4 | ML-001, INFRA-011, ORCH-001, INFRA-014 |
| **Day 4** | P2: Security + Config | 3.5–3.7 | INFRA-008, SEC-005, API-006, FE-005 |
| **Day 5** | P3: Test Infra | 4.1–4.3 | TEST-001, TEST-002, TEST-005, TEST-006, TEST-007 |
| **Day 6** | P3: Documentation | 4.4–4.6 | Root README, ESLint, next.config |
| **Day 7** | P4: Polish | 5.1–5.5 | FE-006, FE-008, AGENT-004, ML-006 |
| **Day 8** | P4: Final Cleanup | 5.6–5.9 | DEVOPS-001, FE-004, PROJECT_TREE |

---

## Expected Outcome After Full Remediation

| Metric | Before | After |
|---|---|---|
| Overall Score | 38/100 | 82–85/100 |
| Runtime Crashers | 12 | 0 |
| Go/No-Go Criteria Passed | 0/9 | 8/9 |
| Backend Test Coverage | ~40% | ~65% |
| Frontend Test Coverage | 0% | ~25% |
| Security Score | 30/100 | 75/100 |
| Documentation Score | 25/100 | 70/100 |

**After Phase 2 (Day 2):** System is functional — server starts, search works, recommendations generate, feedback persists. **Minimum viable for demo.**

**After Phase 4 (Day 6):** System meets basic production criteria. **Deployable with monitoring.**

**After Phase 5 (Day 8):** System is polished and well-documented. **Full production-ready.**

---

*This remediation plan directly addresses every issue found in [AUDIT_REPORT.md](AUDIT_REPORT.md). Issue IDs cross-reference the audit report for traceability. Code samples are illustrative — exact syntax may vary based on current code patterns.*
