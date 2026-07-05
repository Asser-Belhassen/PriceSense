# PriceSense Backend - Production Deployment Guide

This guide covers deploying the PriceSense backend to production.

## 📋 Pre-Deployment Checklist

### Security
- [ ] Generate secure `SECRET_KEY` (min 32 characters)
- [ ] Enable HTTPS/TLS certificates
- [ ] Configure firewall rules
- [ ] Set up WAF (Web Application Firewall)
- [ ] Review CORS_ORIGINS for production domains
- [ ] Enable security headers
- [ ] Set up secrets management (AWS Secrets Manager, Vault)

### Infrastructure
- [ ] PostgreSQL database configured
- [ ] Redis cluster with persistence enabled
- [ ] Qdrant vector DB deployed
- [ ] Load balancer configured
- [ ] CDN for static assets (if any)
- [ ] Domain and DNS configured

### Monitoring
- [ ] Logging aggregation (ELK, CloudWatch, Datadog)
- [ ] Application monitoring (Sentry)
- [ ] Metrics collection (Prometheus)
- [ ] Alerting rules configured
- [ ] Uptime monitoring
- [ ] Performance monitoring (APM)

### Backup & Recovery
- [ ] Database backup schedule
- [ ] Redis persistence configuration
- [ ] Disaster recovery plan
- [ ] Backup restoration tested

## 🚀 Deployment Options

### Option 1: Docker + Docker Compose (Recommended)

#### 1. Create Production Dockerfile

```dockerfile
# backend/app/Dockerfile
FROM python:3.11-slim as builder

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Final stage
FROM python:3.11-slim

WORKDIR /app

# Copy dependencies from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Copy application
COPY . .

# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD python -c "import requests; requests.get('http://localhost:8000/api/v1/health')"

# Run application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

#### 2. Create docker-compose.prod.yml

```yaml
version: '3.8'

services:
  backend:
    build:
      context: ./backend/app
      dockerfile: Dockerfile
    container_name: pricesense-backend
    restart: unless-stopped
    environment:
      - ENVIRONMENT=production
      - SECRET_KEY=${SECRET_KEY}
      - DATABASE_URL=postgresql://postgres:${DB_PASSWORD}@db:5432/pricesense
      - REDIS_URL=redis://redis:6379/0
      - QDRANT_HOST=qdrant
      - QDRANT_PORT=6333
    ports:
      - "8000:8000"
    depends_on:
      - db
      - redis
      - qdrant
    volumes:
      - ./logs:/app/logs
    networks:
      - pricesense-network
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/v1/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s

  db:
    image: postgres:15-alpine
    container_name: pricesense-db
    restart: unless-stopped
    environment:
      - POSTGRES_DB=pricesense
      - POSTGRES_USER=postgres
      - POSTGRES_PASSWORD=${DB_PASSWORD}
    volumes:
      - postgres_data:/var/lib/postgresql/data
    networks:
      - pricesense-network
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    container_name: pricesense-redis
    restart: unless-stopped
    command: redis-server --appendonly yes --requirepass ${REDIS_PASSWORD}
    volumes:
      - redis_data:/data
    networks:
      - pricesense-network
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5

  qdrant:
    image: qdrant/qdrant:latest
    container_name: pricesense-qdrant
    restart: unless-stopped
    volumes:
      - qdrant_data:/qdrant/storage
    networks:
      - pricesense-network
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:6333/"]
      interval: 30s
      timeout: 10s
      retries: 3

  nginx:
    image: nginx:alpine
    container_name: pricesense-nginx
    restart: unless-stopped
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf:ro
      - ./nginx/ssl:/etc/nginx/ssl:ro
      - ./logs/nginx:/var/log/nginx
    depends_on:
      - backend
    networks:
      - pricesense-network

volumes:
  postgres_data:
  redis_data:
  qdrant_data:

networks:
  pricesense-network:
    driver: bridge
```

#### 3. Create nginx.conf

```nginx
upstream backend {
    least_conn;
    server backend:8000;
}

server {
    listen 80;
    server_name pricesense.app www.pricesense.app;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name pricesense.app www.pricesense.app;

    ssl_certificate /etc/nginx/ssl/fullchain.pem;
    ssl_certificate_key /etc/nginx/ssl/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;
    ssl_prefer_server_ciphers on;

    # Security headers
    add_header X-Content-Type-Options nosniff;
    add_header X-Frame-Options DENY;
    add_header X-XSS-Protection "1; mode=block";
    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;

    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api_limit:10m rate=10r/s;
    limit_req zone=api_limit burst=20 nodelay;

    location /api/v1/ {
        proxy_pass http://backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Timeouts
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }

    location / {
        # Frontend (Next.js)
        proxy_pass http://frontend:3000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_cache_bypass $http_upgrade;
    }
}
```

#### 4. Deploy

```bash
# Set environment variables
export SECRET_KEY=$(openssl rand -hex 32)
export DB_PASSWORD=$(openssl rand -hex 16)
export REDIS_PASSWORD=$(openssl rand -hex 16)

# Build and start
docker-compose -f docker-compose.prod.yml up -d --build

# Check logs
docker-compose -f docker-compose.prod.yml logs -f backend

# Scale workers
docker-compose -f docker-compose.prod.yml up -d --scale backend=4
```

### Option 2: Kubernetes (GKE, EKS, AKS)

#### 1. Create k8s/deployment.yaml

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: pricesense-backend
  labels:
    app: pricesense-backend
spec:
  replicas: 3
  selector:
    matchLabels:
      app: pricesense-backend
  template:
    metadata:
      labels:
        app: pricesense-backend
    spec:
      containers:
      - name: backend
        image: gcr.io/YOUR_PROJECT/pricesense-backend:latest
        ports:
        - containerPort: 8000
        env:
        - name: SECRET_KEY
          valueFrom:
            secretKeyRef:
              name: pricesense-secrets
              key: secret-key
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: pricesense-secrets
              key: database-url
        - name: REDIS_URL
          valueFrom:
            secretKeyRef:
              name: pricesense-secrets
              key: redis-url
        resources:
          requests:
            memory: "256Mi"
            cpu: "250m"
          limits:
            memory: "512Mi"
            cpu: "500m"
        livenessProbe:
          httpGet:
            path: /api/v1/health/live
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /api/v1/health/ready
            port: 8000
          initialDelaySeconds: 15
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: pricesense-backend
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 8000
  selector:
    app: pricesense-backend
```

#### 2. Deploy to Kubernetes

```bash
# Build and push image
docker build -t gcr.io/YOUR_PROJECT/pricesense-backend:latest .
docker push gcr.io/YOUR_PROJECT/pricesense-backend:latest

# Create secrets
kubectl create secret generic pricesense-secrets \
  --from-literal=secret-key=$(openssl rand -hex 32) \
  --from-literal=database-url="postgresql://..." \
  --from-literal=redis-url="redis://..."

# Deploy
kubectl apply -f k8s/deployment.yaml

# Check status
kubectl get pods
kubectl logs -f deployment/pricesense-backend

# Scale
kubectl scale deployment pricesense-backend --replicas=5
```

### Option 3: Serverless (AWS Lambda + API Gateway)

Not recommended for this architecture due to multi-agent pipeline complexity and state management.

## 🔧 Post-Deployment

### 1. Verify Deployment

```bash
# Health check
curl https://pricesense.app/api/v1/health

# OpenAPI
curl https://pricesense.app/api/v1/openapi.json

# Test authentication
curl -X POST https://pricesense.app/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"test@example.com","password":"Test123","name":"Test"}'
```

### 2. Configure Monitoring

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'pricesense-backend'
    static_configs:
      - targets: ['backend:8000']
    metrics_path: '/api/v1/metrics'
    basic_auth:
      username: 'admin'
      password: 'your-metrics-password'
```

### 3. Set Up Alerts

```yaml
# alerts.yml
groups:
  - name: pricesense
    rules:
      - alert: HighErrorRate
        expr: rate(http_requests_total{status=~"5.."}[5m]) > 0.05
        for: 5m
        annotations:
          summary: "High error rate detected"

      - alert: SlowResponse
        expr: histogram_quantile(0.95, http_request_duration_seconds_bucket) > 2
        for: 5m
        annotations:
          summary: "95th percentile latency > 2s"
```

### 4. Database Migrations

```bash
# If using Alembic
alembic upgrade head
```

## 🔄 CI/CD Pipeline

### GitHub Actions Example

```yaml
# .github/workflows/deploy.yml
name: Deploy to Production

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Run tests
        run: |
          cd backend/app
          pip install -r requirements.txt
          pytest -v

      - name: Build Docker image
        run: |
          docker build -t pricesense-backend:${{ github.sha }} ./backend/app

      - name: Push to registry
        run: |
          echo ${{ secrets.DOCKER_PASSWORD }} | docker login -u ${{ secrets.DOCKER_USERNAME }} --password-stdin
          docker push pricesense-backend:${{ github.sha }}

      - name: Deploy to production
        run: |
          # Update Kubernetes deployment
          kubectl set image deployment/pricesense-backend backend=pricesense-backend:${{ github.sha }}
```

## 📊 Performance Optimization

### 1. Database Connection Pooling

```python
# app/core/database.py
from sqlalchemy.pool import QueuePool

engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=20,
    max_overflow=40,
    pool_pre_ping=True
)
```

### 2. Redis Connection Pooling

```python
# app/core/redis_store.py
from redis.connection import ConnectionPool

pool = ConnectionPool.from_url(
    settings.REDIS_URL,
    max_connections=50,
    decode_responses=True
)
redis_client = redis.Redis(connection_pool=pool)
```

### 3. Caching Strategy

- Cache search results: 5 minutes
- Cache user profiles: 1 hour
- Cache Thompson parameters: No expiry (persistent)
- Cache traces: 7 days

## 🔒 Security Hardening

### 1. Secrets Management

```bash
# AWS Secrets Manager
aws secretsmanager create-secret \
  --name pricesense/production/secret-key \
  --secret-string "your-secret-key"

# Retrieve in code
import boto3
secret = boto3.client('secretsmanager').get_secret_value(SecretId='pricesense/production/secret-key')
```

### 2. API Rate Limiting

Already implemented per-endpoint. Consider adding:
- IP-based rate limiting
- User-tier based limits
- Distributed rate limiting (Redis)

### 3. DDoS Protection

- Use CloudFlare or AWS Shield
- Implement request throttling
- Add CAPTCHA for auth endpoints

## 📈 Scaling Strategies

### Horizontal Scaling
```bash
# Docker Compose
docker-compose up --scale backend=5

# Kubernetes
kubectl scale deployment pricesense-backend --replicas=10
```

### Vertical Scaling
- Increase CPU/memory per container
- Optimize database queries
- Add database read replicas

### Caching
- Redis for hot data
- CDN for static assets
- Application-level caching

## 🐛 Troubleshooting Production

### High Memory Usage
```bash
# Check container stats
docker stats pricesense-backend

# Profile application
py-spy record -o profile.svg --pid $(pgrep -f uvicorn)
```

### Slow Queries
```bash
# PostgreSQL query analysis
SELECT * FROM pg_stat_statements ORDER BY total_time DESC LIMIT 10;
```

### Redis Issues
```bash
# Check Redis memory
redis-cli INFO memory

# Monitor commands
redis-cli MONITOR
```

## 📞 Support & Maintenance

- **Logs**: Centralized logging (ELK, CloudWatch)
- **Monitoring**: Prometheus + Grafana dashboards
- **Alerts**: PagerDuty, Opsgenie, Slack
- **Documentation**: Keep updated with changes
- **Backups**: Daily automated, tested monthly

---

**Last Updated**: 2026-02-02
**Version**: 1.0.0
