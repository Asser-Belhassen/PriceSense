# Manual Verification Checklist

**Generated:** 2026-02-09
**Last re-baselined:** 2026-06-26
**Purpose:** Human validation steps that cannot be automated

Run through these checks manually after automated tests complete.

> **State as of 2026-06-26 re-baseline:** the system is functionally
> complete for staging deployment. Backend imports cleanly with no Pydantic
> deprecation warnings on the active path. Frontend builds clean under
> `strict: true` TypeScript. Production-grade observability (Prometheus,
> Sentry hook, JSON logging), rate-limiting (Redis-backed), and security
> headers are wired but **not yet enabled by default** — turn them on via
> the env vars listed in [.env.example](.env.example) before going to prod.

> The following items in the original checklist remain accurate but the
> system has moved past several gaps it warned about:
> - Health endpoint now reports per-service status (`/api/health`)
> - JSON logging is available via `LOG_FORMAT=json`
> - `/metrics` endpoint is mounted (set `METRICS_ENABLED=true`, default)
> - Rate-limit errors include `Retry-After` headers and friendly messages

---

## 🔧 Backend Verification

### 1. API Documentation (Swagger UI)
- [ ] Open http://localhost:8000/docs
- [ ] Verify all 6+ endpoints are documented
- [ ] Test `/api/search` endpoint in Swagger UI
- [ ] Test `/api/health` endpoint
- [ ] Test `/api/feedback/action` endpoint
- [ ] Verify request/response schemas are accurate
- [ ] Check example values are realistic

### 2. Agent Flow (End-to-End Manual Test)
- [ ] Start backend: `python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000 --app-dir backend`
- [ ] Make search request with user profile via Swagger
- [ ] Verify response has 10 recommendations
- [ ] Check affordability analysis is present
- [ ] Verify explanations are generated
- [ ] Check Thompson Sampling parameters updated
- [ ] Verify trace_id is returned

### 3. Data Verification (Qdrant)
- [ ] Open Qdrant dashboard: http://localhost:6333/dashboard (if Docker running)
- [ ] Verify 4 collections exist: `products`, `users`, `financial_kb`, `transactions`
- [ ] Check each collection has data (not empty)
- [ ] Verify vector dimensions are 512
- [ ] Check sample embeddings look reasonable

### 4. Redis Verification
- [ ] Run: `redis-cli KEYS "*"` (if Redis running)
- [ ] Verify Thompson keys exist: `thompson:*`
- [ ] Verify cache keys exist: `search:*`
- [ ] Check metrics: `GET metrics:cache_hits`
- [ ] Inspect Thompson parameters for a product: `GET thompson:PRODUCT_ID`

### 5. Logging Verification
- [ ] Check console logs show INFO level messages
- [ ] Verify agent execution is logged
- [ ] Check error handling logs errors with stack traces
- [ ] Verify structured logging format (timestamps, levels)
- [ ] Check logs directory exists: `backend/logs/`

---

## 🌐 Frontend Verification

### 1. Next.js App
- [ ] Frontend running: http://localhost:3000 or http://localhost:3001
- [ ] Landing page loads correctly
- [ ] Search page functional (`/search`)
- [ ] Profile setup works (`/profile`)
- [ ] Dashboard displays data (`/dashboard`)
- [ ] Results display correctly (`/results`)
- [ ] Navigation between pages works

### 2. User Interactions
- [ ] Register new account
- [ ] Login with existing account
- [ ] Create/update financial profile
- [ ] Perform product search
- [ ] View product details
- [ ] Interaction buttons work (view, click, add to cart)

### 3. Mobile Responsiveness
- [ ] Open DevTools (F12)
- [ ] Switch to mobile view (iPhone 12)
- [ ] Verify layout adapts
- [ ] Test touch interactions
- [ ] Check all pages on mobile

---

## 🔒 Security Verification

### 1. Environment Variables
- [ ] `.env` file exists in backend/
- [ ] `.env` is in `.gitignore`
- [ ] No secrets committed to Git (check git log)
- [ ] `GOOGLE_API_KEY` is set and valid
- [ ] All required env vars documented in `.env.example`

### 2. CORS Configuration
- [ ] CORS allows only specific origins (not "*" in production)
- [ ] Credentials are allowed if needed
- [ ] OPTIONS requests work correctly
- [ ] Cross-origin requests from frontend work

### 3. Input Validation
- [ ] Try invalid inputs (empty query, negative prices)
- [ ] Verify backend rejects with 400 Bad Request
- [ ] Error messages are user-friendly (no stack traces exposed)
- [ ] SQL injection attempts blocked
- [ ] XSS attempts sanitized

---

## ⚡ Performance Verification

### 1. Load Testing
- [ ] Install: `pip install locust`
- [ ] Create locustfile.py with search scenarios
- [ ] Run load test with 10 concurrent users for 1 minute
- [ ] Run load test with 100 concurrent users for testability
- [ ] Verify response times stay under 3 seconds (p95)
- [ ] Check error rate < 1%
- [ ] Monitor CPU/memory usage

### 2. Cache Effectiveness
- [ ] Run same query 10 times
- [ ] Verify 2nd+ requests are faster (cache hits)
- [ ] Check cache hit rate >30% over time
- [ ] Verify cache expiration works (TTL)
- [ ] Test cache invalidation on data changes

### 3. Database Query Performance
- [ ] Check Qdrant query times <500ms
- [ ] Verify Redis operations <10ms
- [ ] Monitor slow query logs
- [ ] Check index usage (Qdrant HNSW)

---

## 📚 Documentation Verification

### 1. README.md
- [ ] README.md exists and is up-to-date
- [ ] Installation instructions are clear
- [ ] Prerequisites listed (Python 3.x, Node.js, etc.)
- [ ] Quick start guide works
- [ ] Architecture diagram included
- [ ] API documentation linked

### 2. API Documentation
- [ ] OpenAPI spec is accurate
- [ ] All endpoints documented
- [ ] Request/response examples provided
- [ ] Authentication flow explained
- [ ] Error codes documented

### 3. Deployment Guide
- [ ] Deployment instructions exist
- [ ] Docker setup documented
- [ ] Environment variables explained
- [ ] Scaling considerations mentioned
- [ ] Monitoring setup covered

---

## 🛠️ Error Handling Verification

### 1. Graceful Degradation
- [ ] Stop Qdrant, test graceful failure (fallback to mock data)
- [ ] Stop Redis, test graceful failure (no caching)
- [ ] Invalid API key, test error messages
- [ ] Network timeout, test retry logic
- [ ] Database connection loss, test recovery

### 2. User-Facing Errors
- [ ] 404 errors have friendly message
- [ ] 500 errors logged but don't expose internals
- [ ] Validation errors explain what's wrong
- [ ] Rate limit errors explain wait time

---

## 📊 Monitoring Verification

### 1. Observability
- [ ] Logs are structured (JSON format preferred)
- [ ] Metrics are exported (check `/metrics` endpoint if exists)
- [ ] Health check works: `/api/health`
- [ ] Traces are captured (trace_id in responses)
- [ ] Alerts can be configured

### 2. Key Metrics to Track
- [ ] Request rate (requests/sec)
- [ ] Error rate (%)
- [ ] Response time (p50, p95, p99)
- [ ] Cache hit rate (%)
- [ ] Thompson Sampling convergence
- [ ] Agent execution times

---

## 🧪 Data Quality Verification

### 1. Product Data
- [ ] At least 100 products loaded
- [ ] Products have realistic prices
- [ ] Product descriptions are meaningful
- [ ] Categories are properly tagged
- [ ] Images URLs are valid (if used)

### 2. Financial Rules
- [ ] `financial_kb` collection has rules
- [ ] DTI thresholds are realistic
- [ ] Affordability calculations make sense
- [ ] Edge cases handled (zero income, etc.)

---

## ✅ Production Readiness Checklist

### Critical Path (Must Pass)
- [ ] All automated tests pass
- [ ] Backend serves requests successfully
- [ ] Frontend loads and is interactive
- [ ] Search returns results
- [ ] No critical security vulnerabilities
- [ ] Performance meets targets (<3s p95)

### Optional (Nice-to-Have)
- [ ] Qdrant and Redis running (or fallbacks work)
- [ ] All 5 agents functional
- [ ] Thompson Sampling learning
- [ ] RAGAS scoring working
- [ ] Collaborative filtering active

---

## 📝 Sign-Off

**Date:** ___________
**Tester:** ___________
**Environment:** Development / Staging / Production
**Status:**
- [ ] ✅ **READY FOR PRODUCTION**
- [ ] ⚠️ **READY FOR STAGING** (minor issues)
- [ ] ❌ **NOT READY** (critical issues)

**Notes:**
```
[Add any observations, concerns, or recommendations here]
```

---

## 🚀 Next Steps After Manual Verification

1. **If READY:** Proceed to deployment
2. **If NOT READY:** Create GitHub issues for failures
3. **Document** any workarounds or temporary fixes
4. **Schedule** follow-up tests after fixes

---

**Last Updated:** 2026-02-09
