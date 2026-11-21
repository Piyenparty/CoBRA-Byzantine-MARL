#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/support/runtime/py38/bin/python"
export PYTHONDONTWRITEBYTECODE=1
export PYGAME_HIDE_SUPPORT_PROMPT=1
export MPLBACKEND=Agg
export SDL_VIDEODRIVER=dummy
"$PY" "$ROOT/support/verify_sources.py"
"$PY" -m pip check
"$PY" "$ROOT/support/check_environment.py" > "$ROOT/support/runtime/environment-report.json"
cd "$ROOT/pymarl2_BC"
PYTHONPATH="$PWD/src" "$PY" -c \
  'import main; print("Original training entrypoint imports successfully (no training started).")'
"$PY" "$ROOT/support/training_launcher.py" --config=qmix_predator_prey --env-config=stag_hunt print_config \
    > "$ROOT/support/runtime/training-config.txt"
"$PY" "$ROOT/support/aggregator_launcher.py" --check
"$PY" -m pip freeze > "$ROOT/support/runtime/requirements-linux-installed.txt"
echo "Configuration parsing and aggregator imports passed; no training started."
