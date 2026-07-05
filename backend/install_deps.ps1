#!/usr/bin/env pwsh
# ============================================================
# PriceSense Backend — Dependency Installer (Windows)
# ============================================================
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  PriceSense Backend — Installing Dependencies" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Step 1: Upgrade pip
Write-Host "[1/4] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Step 2: Install PyTorch CPU (lighter, faster install)
Write-Host ""
Write-Host "[2/4] Installing PyTorch (CPU)..." -ForegroundColor Yellow
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Step 3: Install CLIP from GitHub
Write-Host ""
Write-Host "[3/4] Installing OpenAI CLIP from GitHub..." -ForegroundColor Yellow
pip install git+https://github.com/openai/CLIP.git

# Step 4: Install remaining dependencies
Write-Host ""
Write-Host "[4/4] Installing requirements.txt..." -ForegroundColor Yellow
pip install -r requirements.txt

# Verify critical imports
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Verifying critical imports..." -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

python -c @"
import sys
errors = []
for mod in ['fastapi','uvicorn','pydantic','qdrant_client','redis','langchain','langgraph','torch','clip','google.genai']:
    try:
        __import__(mod)
        print(f'  [OK] {mod}')
    except ImportError as e:
        print(f'  [FAIL] {mod}: {e}')
        errors.append(mod)
if errors:
    print(f'\n  WARNING: {len(errors)} modules failed to import: {errors}')
    sys.exit(1)
else:
    print(f'\n  All critical imports verified!')
"@

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  All dependencies installed successfully!" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Red
    Write-Host "  Some imports failed — check output above" -ForegroundColor Red
    Write-Host "============================================================" -ForegroundColor Red
}
