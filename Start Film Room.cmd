@echo off
setlocal
cd /d "%~dp0"
set "BASKETBALL_PYTHON=..\serbia-slovenia-demo\.venv\Scripts\python.exe"
if not exist "%BASKETBALL_PYTHON%" (
  echo The tested Python environment was not found. See docs\film-workspace.md.
  pause
  exit /b 1
)
"%BASKETBALL_PYTHON%" tools\serve_workspace.py --port 8780 --open-browser
if errorlevel 1 (
  echo If Film Room is already running, open http://127.0.0.1:8780 in Chrome.
  pause
)
