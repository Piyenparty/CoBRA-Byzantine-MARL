#!/usr/bin/env bash
set -euo pipefail
followup_dir="$(cd "$(dirname "$0")/.." && pwd)"
export STAGE8_STRATIFIED="$(cd "${STAGE8_STRATIFIED:?Set STAGE8_STRATIFIED}" && pwd)"
mkdir -p "$followup_dir/raw"
source "$STAGE8_STRATIFIED/code/env.sh"
python -u "$followup_dir/code/oracle.py"
