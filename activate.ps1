# ============================================================================
# BrainExe — activation du conda env avec configuration GPU optimale.
#
# Usage (depuis PowerShell, à la racine du projet) :
#   . .\activate.ps1
#
# Le "point espace" (dot-sourcing) est indispensable pour que les variables
# d'environnement persistent dans la session PowerShell courante.
# ============================================================================

# --- 1. Localiser conda -----------------------------------------------------
$condaScripts = "$env:USERPROFILE\miniconda3\Scripts"
if (-not (Test-Path "$condaScripts\conda.exe")) {
    Write-Host "conda introuvable à $condaScripts" -ForegroundColor Red
    return
}

# --- 2. Activer l'env brainexe -----------------------------------------------
# `conda activate` a besoin du profil PowerShell chargé ; on utilise le hook.
$hookOutput = & "$condaScripts\conda.exe" shell.powershell hook | Out-String
Invoke-Expression $hookOutput
conda activate brainexe

# --- 3. Variables GPU + HuggingFace ------------------------------------------
$env:CUDA_VISIBLE_DEVICES = "0"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True,max_split_size_mb:512"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HOME = "$PWD\.hf_cache"
$env:TRANSFORMERS_CACHE = "$PWD\.hf_cache"
$env:TRANSFORMERS_VERBOSITY = "warning"
$env:TOKENIZERS_PARALLELISM = "false"

# --- 4. Rendre le projet importable ------------------------------------------
$env:PYTHONPATH = "$PWD;$PWD\backend"

# --- 5. Confirmation visuelle ------------------------------------------------
Write-Host ""
Write-Host "brainexe activé" -ForegroundColor Green
Write-Host ("  Python : {0}" -f (python -c "import sys; print(sys.version.split()[0])"))
$gpuInfo = python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" 2>&1
Write-Host ("  GPU    : {0}" -f $gpuInfo)
Write-Host ("  torch  : {0}" -f (python -c "import torch; print(torch.__version__)"))
Write-Host ("  CUDA   : {0}" -f (python -c "import torch; print(torch.version.cuda or 'n/a')"))
Write-Host ""
