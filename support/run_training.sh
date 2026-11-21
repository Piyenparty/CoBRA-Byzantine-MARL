#!/usr/bin/env bash
# Explicit manual entry point. Not executed during environment setup.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$ROOT/support/runtime/py38/bin:$PATH"
export PYTHONIOENCODING=utf-8
export PYTHONDONTWRITEBYTECODE=1
export SDL_VIDEODRIVER=dummy
cd "$ROOT/pymarl2_BC"
exec python "$ROOT/support/training_launcher.py" --config=qmix_predator_prey --env-config=stag_hunt \
  with env_args.map_name=stag_hunt "$@"
