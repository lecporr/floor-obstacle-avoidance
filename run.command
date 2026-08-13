#!/bin/bash
# ============================================================================
#  One-click launcher (macOS: double-click this file) — LIVE CAMERA mode.
#  First run sets up a virtual environment and installs dependencies (~1-2 min);
#  after that it starts in a few seconds. It opens the dashboard in your browser.
#
#  Gatekeeper note: the FIRST time, macOS may block a downloaded .command file.
#  If double-click does nothing, right-click the file -> Open -> Open.
#  Close the Terminal window (or press Ctrl+C) to stop the demo.
# ============================================================================
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
PORT="${PORT:-5001}"
URL="http://127.0.0.1:${PORT}"

pause_exit(){ echo; read -n1 -s -r -p "Press any key to close this window."; echo; exit 1; }
trap 'echo; echo ">> Something went wrong — see the messages above."; pause_exit' ERR

command -v python3 >/dev/null 2>&1 || {
  echo ">> Python 3 not found. Install it from https://www.python.org/downloads/ and try again."
  pause_exit; }

if [ ! -d ".venv" ]; then
  echo ">> First run: creating a private Python environment…"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f ".venv/.installed" ]; then
  echo ">> Installing dependencies (one time only, ~1-2 minutes)…"
  python -m pip install --quiet --upgrade pip
  pip install --quiet -r requirements.txt
  touch .venv/.installed
fi

# Use fine-tuned weights automatically if you've trained them; else the base model.
WEIGHTS="yolov8n.pt"
BEST="runs/detect/floor_obstacles/weights/best.pt"
[ -f "$BEST" ] && WEIGHTS="$BEST"

echo ">> Starting dashboard at ${URL}"
echo ">> (LIVE camera mode. If the webcam can't open, it auto-switches to the"
echo ">>  synthetic demo so the screen is never blank. Close window / Ctrl+C to stop.)"
( sleep 2; (command -v open >/dev/null && open "$URL") || (command -v xdg-open >/dev/null && xdg-open "$URL") || true ) &

exec python src/app/server.py --port "$PORT" --weights "$WEIGHTS" ${DEMO_ARGS:-}
