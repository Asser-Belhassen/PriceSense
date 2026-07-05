@echo off
REM =========================================================================
REM BrainExe - activation du conda env pour cmd.exe.
REM
REM Usage (depuis cmd.exe, a la racine du projet) :
REM   activate.bat
REM
REM Pour PowerShell, utiliser plutot :   . .\activate.ps1
REM =========================================================================

set "CONDA_ROOT=%USERPROFILE%\miniconda3"

if not exist "%CONDA_ROOT%\Scripts\activate.bat" (
    echo conda introuvable a %CONDA_ROOT%
    exit /b 1
)

REM --- Activer conda + env brainexe ---
call "%CONDA_ROOT%\Scripts\activate.bat" brainexe
if errorlevel 1 (
    echo Echec activation env brainexe
    exit /b 1
)

REM --- Variables GPU + HuggingFace ---
set "CUDA_VISIBLE_DEVICES=0"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512"
set "HF_HUB_DISABLE_XET=1"
set "HF_HOME=%CD%\.hf_cache"
set "TRANSFORMERS_CACHE=%CD%\.hf_cache"
set "TRANSFORMERS_VERBOSITY=warning"
set "TOKENIZERS_PARALLELISM=false"

REM --- Rendre le projet importable ---
set "PYTHONPATH=%CD%;%CD%\backend"

REM --- Confirmation visuelle ---
echo.
echo brainexe active
for /f "delims=" %%a in ('python -c "import sys; print(sys.version.split()[0])"') do echo   Python : %%a
for /f "delims=" %%a in ('python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" 2^>NUL') do echo   GPU    : %%a
for /f "delims=" %%a in ('python -c "import torch; print(torch.__version__)"') do echo   torch  : %%a
for /f "delims=" %%a in ('python -c "import torch; print(torch.version.cuda or 'n/a')"') do echo   CUDA   : %%a
echo.
