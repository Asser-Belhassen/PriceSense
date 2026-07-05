@echo off
cd /d "%~dp0backend"
echo Starting PriceSense Backend...
echo This may take 2-3 minutes to load AI models.
python -m uvicorn main:app --host 0.0.0.0 --port 8000
pause
