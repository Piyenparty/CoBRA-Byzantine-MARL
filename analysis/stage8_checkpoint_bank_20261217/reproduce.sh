#!/usr/bin/env bash
# Usage: bash reproduce.sh [new-output-dir] from any directory
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
O="${1:-$(mktemp -d)}"
mkdir -p "$O"
test ! -e "$O/metrics.csv"
cp "$D/events.csv" "$O/events.csv"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$D/code/evaluate.py" "$O"
python "$D/code/check_results.py" "$O"
cmp "$O/metrics.csv" "$D/metrics.csv"
echo "Verified $O/metrics.csv"
