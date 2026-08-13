#!/bin/bash
# ============================================================================
#  One-click launcher (macOS: double-click) — SYNTHETIC DEMO mode.
#  NO camera and NO model needed: a scripted scene continuously cycles through
#  cruise / steer / stop-reverse so the dashboard always stays active when a
#  camera or model is unavailable.
#
#  Gatekeeper note: if double-click does nothing the first time,
#  right-click the file -> Open -> Open. Ctrl+C or close the window to stop.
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

echo ">> Starting SYNTHETIC DEMO dashboard at ${URL}  (no camera needed)."
echo ">> Close the window or press Ctrl+C to stop."
( sleep 2; (command -v open >/dev/null && open "$URL") || (command -v xdg-open >/dev/null && xdg-open "$URL") || true ) &

exec python src/app/server.py --port "$PORT" --demo
