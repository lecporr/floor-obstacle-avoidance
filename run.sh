#!/bin/bash
# Terminal launcher (macOS/Linux). Same as double-clicking run.command.
#   ./run.sh            live camera (auto-falls back to synthetic demo)
#   ./run.sh --demo     force the synthetic demo (no camera/model)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$1" = "--demo" ]; then
  exec "$DIR/run-demo.command"
else
  exec "$DIR/run.command"
fi
