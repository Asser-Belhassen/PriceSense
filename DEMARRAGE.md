# Démarrage rapide — FinCommerce Engine

> Version concise en français de [INSTALLATION.md](INSTALLATION.md).

## Prérequis

- Python **3.11** (3.10 / 3.12 acceptés)
- Node.js 20 LTS
- Docker Desktop

## En cinq commandes

```powershell
# 1. Backend Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# 2. Configuration
copy .env.example .env   # éditer GOOGLE_API_KEY au minimum

# 3. Infra (Qdrant + Redis)
docker compose up -d qdrant redis

# 4. Backend (dev)
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --app-dir backend

# 5. Frontend (autre terminal)
npm install --legacy-peer-deps
npm run dev
```

URLs utiles :
- API :       http://localhost:8000/api/docs
- App :       http://localhost:3000
- Métriques : http://localhost:8000/metrics
- Santé :     http://localhost:8000/api/health

Pour le détail (Docker prod, observabilité, dépannage), voir
[INSTALLATION.md](INSTALLATION.md).
