#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "$0")/.." && pwd)"
export STAGE8_BANK="$(cd "${STAGE8_BANK:?}" && pwd)"
runtime="$STAGE8_BANK/runtime"
export PYTHONPATH="$project/reference:$project/code:$runtime/pymarl2_BC/src:$runtime/analysis/stage8_validation_loss/20261217-1226:$STAGE8_BANK/code"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy PYTHONDONTWRITEBYTECODE=1
cd "$runtime"
pids=()
for seed in 93401 93403 93407 93409 93411 93413; do
 python -u "$project/code/simulate.py" "$seed-50000" >"$project/logs/replay-$seed.log" 2>&1 &
 pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
