@echo off
setlocal
cd /d "%~dp0"
py -3.12 tools\setup_full_analysis.py %*
if errorlevel 1 (
  echo Setup did not finish. Read the message above.
  pause
  exit /b 1
)
echo Ready. Double-click Start Film Room.cmd to open the app.
pause
