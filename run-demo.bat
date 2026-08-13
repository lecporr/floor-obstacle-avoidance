@echo off
REM ============================================================================
REM  One-click launcher (Windows: double-click) - SYNTHETIC DEMO mode.
REM  NO camera and NO model needed: a scripted scene cycles cruise / steer /
REM  stop-reverse so the dashboard remains active without a camera or model.
REM  Close this window to stop the demo.
REM ============================================================================
setlocal
cd /d "%~dp0"
set PORT=5001
set URL=http://127.0.0.1:%PORT%

where python >nul 2>&1
if errorlevel 1 (
  echo Python 3 not found. Install it from https://www.python.org/downloads/
  echo Make sure to check "Add python.exe to PATH" during install.
  pause
  exit /b 1
)

if not exist ".venv\" (
  echo First run: creating a private Python environment...
  python -m venv .venv
)
call ".venv\Scripts\activate.bat"

if not exist ".venv\.installed" (
  echo Installing dependencies ^(one time only, ~1-2 minutes^)...
  python -m pip install --quiet --upgrade pip
  pip install --quiet -r requirements.txt
  if errorlevel 1 ( echo Dependency install failed - see messages above. & pause & exit /b 1 )
  type nul > ".venv\.installed"
)

echo Starting SYNTHETIC DEMO dashboard at %URL%  (no camera needed).
echo Close this window to stop.
start "" cmd /c "timeout /t 3 >nul & start %URL%"
python src\app\server.py --port %PORT% --demo
pause
