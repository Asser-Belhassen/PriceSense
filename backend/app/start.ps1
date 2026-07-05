# PriceSense Backend - Quick Start Script
# Run this to start the development server

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "   PriceSense Backend - Quick Start" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Python is installed
Write-Host "[1/5] Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ Found: $pythonVersion" -ForegroundColor Green
}
catch {
    Write-Host "✗ Python not found. Please install Python 3.11+" -ForegroundColor Red
    exit 1
}

# Check if virtual environment exists
Write-Host ""
Write-Host "[2/5] Checking virtual environment..." -ForegroundColor Yellow
if (Test-Path ".venv") {
    Write-Host "✓ Virtual environment exists" -ForegroundColor Green
    & .venv\Scripts\Activate.ps1
}
else {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
    & .venv\Scripts\Activate.ps1
    Write-Host "✓ Virtual environment created" -ForegroundColor Green
}

# Install dependencies
Write-Host ""
Write-Host "[3/5] Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt --quiet
Write-Host "✓ Dependencies installed" -ForegroundColor Green

# Check .env file
Write-Host ""
Write-Host "[4/5] Checking environment configuration..." -ForegroundColor Yellow
if (Test-Path ".env") {
    Write-Host "✓ .env file found" -ForegroundColor Green
}
else {
    Write-Host "⚠ .env file not found. Creating from template..." -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
    Write-Host "✓ .env created. Please edit with your settings." -ForegroundColor Green
    Write-Host "  At minimum, change the SECRET_KEY!" -ForegroundColor Red
}

# Check Redis
Write-Host ""
Write-Host "[5/5] Checking Redis availability..." -ForegroundColor Yellow
try {
    $redisTest = Test-NetConnection -ComputerName localhost -Port 6379 -WarningAction SilentlyContinue
    if ($redisTest.TcpTestSucceeded) {
        Write-Host "✓ Redis is running on localhost:6379" -ForegroundColor Green
    }
    else {
        Write-Host "⚠ Redis not detected. Some features will use fallback." -ForegroundColor Yellow
        Write-Host "  To install Redis: docker run -d -p 6379:6379 redis:7-alpine" -ForegroundColor Cyan
    }
}
catch {
    Write-Host "⚠ Could not check Redis. Continuing anyway..." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "   Starting PriceSense Backend" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Server will be available at:" -ForegroundColor Green
Write-Host "  • API: http://localhost:8000/api/v1" -ForegroundColor White
Write-Host "  • Docs: http://localhost:8000/api/v1/docs" -ForegroundColor White
Write-Host "  • OpenAPI: http://localhost:8000/api/v1/openapi.json" -ForegroundColor White
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

# Start the server
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
