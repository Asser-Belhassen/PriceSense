# Script d'installation automatique des prérequis
# Installation automatique de Node.js et pnpm

Write-Host "`n=== VERIFICATION ET INSTALLATION DES PREREQUIS ===" -ForegroundColor Cyan

# 1. Vérifier Python
Write-Host "`n[1/5] Vérification de Python..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✅ Python installé: $pythonVersion" -ForegroundColor Green
}
catch {
    Write-Host "❌ Python non trouvé" -ForegroundColor Red
    exit 1
}

# 2. Vérifier Node.js
Write-Host "`n[2/5] Vérification de Node.js..." -ForegroundColor Yellow
try {
    $nodeVersion = node --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Node.js installé: $nodeVersion" -ForegroundColor Green
    }
    else {
        throw
    }
}
catch {
    Write-Host "❌ Node.js non installé" -ForegroundColor Red
    Write-Host "`n📥 Téléchargement de Node.js LTS..." -ForegroundColor Cyan

    $nodeUrl = "https://nodejs.org/dist/v20.11.0/node-v20.11.0-x64.msi"
    $installerPath = "$env:TEMP\nodejs-installer.msi"

    try {
        Invoke-WebRequest -Uri $nodeUrl -OutFile $installerPath -UseBasicParsing
        Write-Host "✅ Téléchargement terminé" -ForegroundColor Green

        Write-Host "`n📦 Installation de Node.js..." -ForegroundColor Cyan
        Write-Host "⚠️  Veuillez suivre les instructions de l'installateur" -ForegroundColor Yellow
        Start-Process msiexec.exe -ArgumentList "/i `"$installerPath`" /qb" -Wait

        Write-Host "`n⚠️  IMPORTANT: Fermez et rouvrez PowerShell après l'installation!" -ForegroundColor Yellow
        Write-Host "Puis relancez ce script: .\install_prerequisites.ps1" -ForegroundColor Yellow
        exit 0
    }
    catch {
        Write-Host "❌ Erreur lors du téléchargement: $_" -ForegroundColor Red
        Write-Host "`n📌 Installation manuelle requise:" -ForegroundColor Yellow
        Write-Host "   1. Visitez: https://nodejs.org/" -ForegroundColor White
        Write-Host "   2. Téléchargez Node.js LTS (Windows Installer .msi)" -ForegroundColor White
        Write-Host "   3. Exécutez l'installateur" -ForegroundColor White
        Write-Host "   4. Redémarrez PowerShell" -ForegroundColor White
        exit 1
    }
}

# 3. Vérifier npm
Write-Host "`n[3/5] Vérification de npm..." -ForegroundColor Yellow
try {
    $npmVersion = npm --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ npm installé: v$npmVersion" -ForegroundColor Green
    }
    else {
        throw
    }
}
catch {
    Write-Host "❌ npm non trouvé (devrait être installé avec Node.js)" -ForegroundColor Red
    Write-Host "   Redémarrez PowerShell si vous venez d'installer Node.js" -ForegroundColor Yellow
    exit 1
}

# 4. Installer pnpm
Write-Host "`n[4/5] Vérification/Installation de pnpm..." -ForegroundColor Yellow
try {
    $pnpmVersion = pnpm --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ pnpm déjà installé: v$pnpmVersion" -ForegroundColor Green
    }
    else {
        throw
    }
}
catch {
    Write-Host "📦 Installation de pnpm..." -ForegroundColor Cyan
    npm install -g pnpm
    if ($LASTEXITCODE -eq 0) {
        $pnpmVersion = pnpm --version 2>&1
        Write-Host "✅ pnpm installé: v$pnpmVersion" -ForegroundColor Green
    }
    else {
        Write-Host "❌ Erreur lors de l'installation de pnpm" -ForegroundColor Red
        exit 1
    }
}

# 5. Vérifier Docker
Write-Host "`n[5/5] Vérification de Docker..." -ForegroundColor Yellow
try {
    $dockerVersion = docker --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Docker installé: $dockerVersion" -ForegroundColor Green

        # Vérifier si Docker Desktop est lancé
        $dockerInfo = docker info 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Host "✅ Docker Desktop est en cours d'exécution" -ForegroundColor Green
        }
        else {
            Write-Host "⚠️  Docker installé mais Docker Desktop n'est pas lancé" -ForegroundColor Yellow
            Write-Host "   Lancez Docker Desktop avant de démarrer l'application" -ForegroundColor Yellow
        }
    }
    else {
        throw
    }
}
catch {
    Write-Host "❌ Docker non installé" -ForegroundColor Red
    Write-Host "`n📌 Installation manuelle requise:" -ForegroundColor Yellow
    Write-Host "   1. Visitez: https://www.docker.com/products/docker-desktop/" -ForegroundColor White
    Write-Host "   2. Téléchargez Docker Desktop pour Windows" -ForegroundColor White
    Write-Host "   3. Exécutez l'installateur" -ForegroundColor White
    Write-Host "   4. Redémarrez l'ordinateur si demandé" -ForegroundColor White
    Write-Host "   5. Lancez Docker Desktop" -ForegroundColor White
}

# Résumé
Write-Host "`n=== RESUME ===" -ForegroundColor Cyan
Write-Host "✅ Python: OK" -ForegroundColor Green
Write-Host "✅ Node.js: OK" -ForegroundColor Green
Write-Host "✅ npm: OK" -ForegroundColor Green
Write-Host "✅ pnpm: OK" -ForegroundColor Green

# Installer les dépendances frontend
Write-Host "`n📦 Installation des dépendances frontend..." -ForegroundColor Cyan
if (Test-Path "frontend/package.json") {
    Push-Location frontend
    pnpm install
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Dépendances frontend installées" -ForegroundColor Green
    }
    else {
        Write-Host "❌ Erreur lors de l'installation des dépendances frontend" -ForegroundColor Red
    }
    Pop-Location
}
else {
    Write-Host "⚠️  frontend/package.json introuvable" -ForegroundColor Yellow
}

Write-Host "`n🎉 INSTALLATION TERMINEE!" -ForegroundColor Green
Write-Host "`nProchaines étapes:" -ForegroundColor Cyan
Write-Host "1. Lancez Docker Desktop" -ForegroundColor White
Write-Host "2. Démarrez les services: docker-compose up -d" -ForegroundColor White
Write-Host "3. Lancez le backend: cd backend; python main.py" -ForegroundColor White
Write-Host "4. Lancez le frontend: cd frontend; pnpm dev" -ForegroundColor White
Write-Host "`nVoir INSTALLATION.md pour plus de détails" -ForegroundColor Gray
