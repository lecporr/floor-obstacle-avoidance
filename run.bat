@echo off
REM ============================================================================
REM  One-click launcher (Windows: double-click) - LIVE CAMERA mode.
REM  First run sets up a virtual environment and installs dependencies
REM  (~1-2 min); after that it starts in seconds and opens the dashboard.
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

set WEIGHTS=yolov8n.pt
if exist "runs\detect\floor_obstacles\weights\best.pt" set WEIGHTS=runs\detect\floor_obstacles\weights\best.pt

echo Starting dashboard at %URL%
echo (LIVE camera mode; auto-falls back to the synthetic demo if no webcam. Close window to stop.)
start "" cmd /c "timeout /t 3 >nul & start %URL%"
python src\app\server.py --port %PORT% --weights "%WEIGHTS%"
pause
