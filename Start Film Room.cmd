@echo off
setlocal
cd /d "%~dp0"
set "BASKETBALL_PYTHON=.venv\Scripts\python.exe"
if not exist "%BASKETBALL_PYTHON%" (
  echo First run: py -3.12 tools\setup_environment.py
  pause
  exit /b 1
)
"%BASKETBALL_PYTHON%" -m basketball_ai --port 8780 --open-browser
if errorlevel 1 (
  echo If Film Room is already running, open http://127.0.0.1:8780 in Chrome.
  pause
)
