#!/usr/bin/env bash
set -euo pipefail
export STAGE8_STRATIFIED="$(cd "${STAGE8_STRATIFIED:?}" && pwd)"
project="$(cd "$(dirname "$0")/.." && pwd)"
source "$STAGE8_STRATIFIED/code/env.sh"
export PYTHONPATH="$STAGE8_STRATIFIED/code:$PYTHONPATH"
pids=()
for role in "${@}"; do
  case "$role" in
    calibration) seeds=(127 131 137);;
    assessment) seeds=(139 149 151);;
    expanded) seeds=(92101 92103 92107 92111);;
    *) exit 2;;
  esac
  mkdir -p "$project/raw/$role" "$project/logs"
  for s in "${seeds[@]}"; do
    python -u "$project/code/simulate.py" "$role" "$s-50000" >"$project/logs/$role-$s.log" 2>&1 &
    pids+=("$!")
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
