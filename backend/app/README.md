# PriceSense Backend API

Production-ready FastAPI backend for the PriceSense AI shopping assistant with multi-agent architecture.

## 🏗️ Architecture

### Tech Stack
- **Framework**: FastAPI (Python 3.11+)
- **Authentication**: JWT with refresh token rotation
- **Vector DB**: Qdrant (product embeddings)
- **Cache/RL**: Redis (Thompson Sampling, rate limiting)
- **Agent System**: Multi-agent pipeline with observability

### Multi-Agent Pipeline

1. **Discovery Agent** - Semantic product search using vector embeddings
2. **Financial Analyzer** - Affordability assessment based on user profile
3. **PathFinder Agent** - Alternative product suggestions
4. **Ranking Agent** - Thompson Sampling optimization
5. **Explainer Agent** - Human-readable recommendations

## 📋 Prerequisites

- Python 3.11+
- Redis server
- Qdrant vector database (optional, has mock fallback)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd backend/app
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your configuration
```

**Critical**: Change `SECRET_KEY` in production!

### 3. Start Redis

```bash
# Using Docker
docker run -d -p 6379:6379 redis:7-alpine

# Or use existing Redis instance
```

### 4. Run the Server

```bash
# Development
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Server will be available at:
- API: http://localhost:8000/api/v1
- Docs: http://localhost:8000/api/v1/docs
- OpenAPI: http://localhost:8000/api/v1/openapi.json

## 📚 API Endpoints

### Authentication

```
POST   /api/v1/auth/register    - Register new user
POST   /api/v1/auth/login       - Login (returns JWT + httpOnly cookie)
POST   /api/v1/auth/refresh     - Refresh access token
POST   /api/v1/auth/logout      - Logout (revokes tokens)
GET    /api/v1/auth/me          - Get current user info
```

### Profile

```
POST   /api/v1/profile          - Create/update financial profile
GET    /api/v1/profile          - Get user profile
GET    /api/v1/profile/health   - Get financial health metrics
```

### Search & Recommendations

```
POST   /api/v1/search           - Search products with AI analysis
POST   /api/v1/search/interaction - Record user interaction (Thompson Sampling)
```

### Observability

```
GET    /api/v1/trace/{trace_id} - Get agent trace by ID
GET    /api/v1/trace            - List user's traces
GET    /api/v1/health           - Health check
GET    /api/v1/health/ready     - Readiness probe
GET    /api/v1/health/live      - Liveness probe
GET    /api/v1/metrics          - System metrics (admin only)
```

## 🔐 Authentication Flow

1. **Register/Login**: Receive access token (JWT) + refresh token (httpOnly cookie)
2. **Access Protected Endpoints**: Include `Authorization: Bearer <token>` header
3. **Token Refresh**: POST to `/auth/refresh` with cookie to get new access token
4. **Logout**: Revokes tokens and clears session

### Token Lifetimes
- Access Token: 15 minutes
- Refresh Token: 7 days

## 🎯 Agent Trace Structure

Every search generates a trace:

```json
{
  "trace_id": "uuid",
  "request_id": "uuid",
  "user_id": "user_123",
  "agents": [
    {
      "agent": "discovery",
      "started_at": "2024-01-15T10:30:00Z",
      "duration_ms": 42,
      "input": {"query": "laptop"},
      "output": {"products_found": 50},
      "decision": "PASS",
      "confidence": 0.92
    },
    {
      "agent": "financial",
      "duration_ms": 38,
      "decision": "WARN",
      "decision_reason": "2 products exceed safe limits"
    },
    {
      "agent": "pathfinder",
      "duration_ms": 25,
      "output": {"alternatives_found": 3}
    },
    {
      "agent": "ranking",
      "duration_ms": 15,
      "output": {
        "method": "thompson_sampling",
        "selected_order": ["prod_1", "prod_2", "prod_3"]
      }
    },
    {
      "agent": "explainer",
      "duration_ms": 12,
      "output": {"summaries": {...}}
    }
  ],
  "total_duration_ms": 132,
  "final_decision": "APPROVE",
  "products_returned": 15
}
```

Traces are stored in Redis (7-day TTL) and available via `/api/v1/trace/{trace_id}`.

## 🧪 Testing

### Run Tests

```bash
pytest app/tests/ -v
```

### Test Coverage

- ✅ Authentication (register, login, refresh, logout)
- ✅ Profile management (create, get, financial health)
- ✅ Product search with financial analysis
- ✅ User interaction tracking
- ✅ Agent trace retrieval
- ✅ Health checks
- ✅ OpenAPI schema validation

## 🔧 Configuration

### Environment Variables

| Variable            | Description                       | Default                     |
| ------------------- | --------------------------------- | --------------------------- |
| `SECRET_KEY`        | JWT signing key (CHANGE IN PROD!) | -                           |
| `DEBUG`             | Debug mode                        | `false`                     |
| `ENVIRONMENT`       | Environment name                  | `production`                |
| `REDIS_URL`         | Redis connection string           | `redis://localhost:6379/0`  |
| `QDRANT_HOST`       | Qdrant server host                | `localhost`                 |
| `QDRANT_PORT`       | Qdrant server port                | `6333`                      |
| `RATE_LIMIT_LOGIN`  | Login attempts/min                | `5`                         |
| `RATE_LIMIT_SEARCH` | Search requests/min               | `30`                        |
| `CORS_ORIGINS`      | Allowed origins (JSON array)      | `["http://localhost:3000"]` |

## 🚨 Error Handling

All errors follow a consistent format:

```json
{
  "error_code": "ERROR_CODE",
  "message": "Human readable message",
  "details": {},
  "trace_id": "uuid"
}
```

### Error Codes

- `INVALID_CREDENTIALS` - Wrong email/password
- `TOKEN_EXPIRED` - JWT expired
- `UNAUTHORIZED` - Not authenticated
- `FORBIDDEN` - Insufficient permissions
- `PROFILE_NOT_FOUND` - No financial profile
- `SEARCH_FAILED` - Search error
- `RATE_LIMITED` - Too many requests
- `HIGH_RISK` - Product exceeds financial limits

## 📊 Rate Limiting

Implemented per-endpoint:
- **Login**: 5 attempts/minute
- **Search**: 30 requests/minute
- **General**: 100 requests/minute

Rate limiting uses Redis in production, in-memory fallback for development.

## 🔄 Thompson Sampling

User interactions (view, click, purchase) update Thompson Sampling parameters in Redis:

```python
# Alpha (successes) and Beta (failures) per product
thompson:{product_id}:alpha  # Incremented on positive interactions
thompson:{product_id}:beta   # Incremented on negative interactions
```

Ranking agent samples from Beta(α, β) distribution to balance exploration/exploitation.

## 🐳 Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

```bash
docker build -t pricesense-backend .
docker run -p 8000:8000 --env-file .env pricesense-backend
```

## 📈 Production Checklist

- [ ] Change `SECRET_KEY` to random 32+ character string
- [ ] Set `ENVIRONMENT=production`
- [ ] Configure PostgreSQL instead of in-memory storage
- [ ] Enable HTTPS (TLS certificates)
- [ ] Set specific `CORS_ORIGINS`
- [ ] Configure external Redis with persistence
- [ ] Set up monitoring (Prometheus, Sentry)
- [ ] Enable rate limiting with Redis
- [ ] Configure log aggregation
- [ ] Set up database backups
- [ ] Implement database migrations (Alembic)
- [ ] Add connection pooling
- [ ] Configure load balancer
- [ ] Set up CI/CD pipeline

## 🔒 Security Features

- ✅ JWT with refresh token rotation
- ✅ httpOnly cookies for refresh tokens
- ✅ Token blacklisting on logout
- ✅ Password hashing with bcrypt
- ✅ Rate limiting per endpoint
- ✅ CORS configuration
- ✅ Security headers (CSP, XSS protection)
- ✅ Input validation with Pydantic
- ✅ SQL injection protection (parameterized queries)
- ✅ Session ID tracking

## 🐛 Troubleshooting

### Redis Connection Failed
```bash
# Check if Redis is running
redis-cli ping
# Should return PONG

# Start Redis if needed
docker run -d -p 6379:6379 redis:7-alpine
```

### Import Errors
```bash
# Ensure you're in the right directory
cd backend/app
python -c "import app.main"
```

### Port Already in Use
```bash
# Kill process on port 8000
# Linux/Mac
lsof -ti:8000 | xargs kill -9

# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

## 📖 API Documentation

Full interactive API documentation available at:
- Swagger UI: http://localhost:8000/api/v1/docs
- ReDoc: http://localhost:8000/api/v1/redoc

## 🤝 Contributing

1. Follow existing code structure
2. Add tests for new features
3. Update OpenAPI schemas
4. Document new endpoints in README
5. Ensure all tests pass: `pytest -v`

## 📄 License

Proprietary - PriceSense Project
