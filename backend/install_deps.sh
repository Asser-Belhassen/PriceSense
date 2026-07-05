#!/bin/bash
set -e

echo ""
echo "============================================================"
echo "  PriceSense Backend — Installing Dependencies"
echo "============================================================"
echo ""

# Step 1: Upgrade pip
echo "[1/4] Upgrading pip..."
python -m pip install --upgrade pip

# Step 2: Install PyTorch CPU (lighter, faster install)
echo ""
echo "[2/4] Installing PyTorch (CPU)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Step 3: Install CLIP from GitHub
echo ""
echo "[3/4] Installing OpenAI CLIP from GitHub..."
pip install git+https://github.com/openai/CLIP.git

# Step 4: Install remaining dependencies
echo ""
echo "[4/4] Installing requirements.txt..."
pip install -r requirements.txt

# Verify critical imports
echo ""
echo "============================================================"
echo "  Verifying critical imports..."
echo "============================================================"

python -c "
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
"

echo ""
echo "============================================================"
echo "  ✅ All dependencies installed successfully!"
echo "============================================================"
