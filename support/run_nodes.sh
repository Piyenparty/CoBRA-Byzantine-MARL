#!/usr/bin/env bash
# Explicit manual entry point. Starts only the supplied 8-node configuration.
# Stops only the processes created by this script, never unrelated Python jobs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/support/runtime/build/DistSys"
[[ -x "$BIN" ]] || { echo "Build DistSys first." >&2; exit 1; }
mkdir -p /dev/shm/shared_sync "$ROOT/support/runtime/node-logs"
if find /dev/shm/shared_sync -mindepth 1 -print -quit | grep -q .; then
  echo "Shared directory is not empty. Archive previous run files before starting." >&2
  exit 1
fi
export PATH="$ROOT/support/bin:$ROOT/support/runtime/py38/bin:$ROOT/support/runtime/go-py27/bin:$PATH"
export LD_LIBRARY_PATH="$ROOT/support/runtime/go-py27/lib:${LD_LIBRARY_PATH:-}"
# Go launches Python 3 as a subprocess. Do not export a Python-2 PYTHONHOME to it.
unset PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1
pids=()
cleanup() {
  if ((${#pids[@]})); then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cd "$ROOT/biscotti/DistSys"
for node in {0..7}; do
  "$BIN" -i="$node" -t=8 -d=mnist -c=0 -np=false \
    > "$ROOT/support/runtime/node-logs/node-$node.log" 2>&1 &
  pids+=("$!")
done
wait -n
echo "A node exited; stopping the remaining nodes. Inspect support/runtime/node-logs." >&2
exit 1
