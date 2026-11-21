#!/usr/bin/env bash
# Run from WSL Ubuntu. Installs dependencies only; never starts training.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/support/runtime/py38/bin/python"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_DEFAULT_TIMEOUT=120
"$PY" -m pip install --index-url https://pypi.org/simple \
  setuptools==59.8.0 wheel==0.38.4 Cython==0.29.37
"$PY" -m pip install --index-url https://pypi.org/simple --no-build-isolation \
  -r "$ROOT/support/requirements-linux.txt"
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==1.12.1+cpu
"$PY" -m pip install --index-url https://pypi.org/simple \
  'https://github.com/oxwhirl/smac/archive/26f4c4e4d1ebeaf42ecc2d0af32fac0774ccc678.zip'
"$PY" -m pip check
"$PY" -m pip freeze > "$ROOT/support/runtime/requirements-linux-installed.txt"
