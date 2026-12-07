@echo off
rem NeuroRoute one-command demo launcher: check/start Ollama -> start server -> open browser.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

where uv >nul 2>nul
if %errorlevel%==0 (set "UV=uv") else (set "UV=python -m uv")

echo [1/3] Syncing Python environment...
%UV% sync --quiet
if errorlevel 1 goto :fail

echo [2/3] Checking Ollama...
%UV% run python scripts\start_ollama.py --check
if errorlevel 1 (
  echo        starting Ollama with NeuroRoute settings...
  %UV% run python scripts\start_ollama.py
  if errorlevel 1 goto :fail
)

echo [3/3] Starting NeuroRoute at http://127.0.0.1:8000/  (Ctrl+C to stop)
%UV% run python scripts\serve.py
goto :eof

:fail
echo.
echo NeuroRoute failed to start. See the messages above and logs\ollama.log.
pause
exit /b 1
