#!/usr/bin/env bash
# Compile only. Keep the original Go manifests and source files unchanged.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV="$ROOT/support/runtime/go-py27"
BUILD="$ROOT/support/runtime/build"
mkdir -p "$BUILD"
export PATH="$ENV/bin:$PATH"
export PKG_CONFIG_PATH="$ENV/lib/pkgconfig"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export GOPATH="$ROOT/support/runtime/gopath"
export GOCACHE="$ROOT/support/runtime/gocache"
export GO111MODULE=on
export CGO_ENABLED=1
export CC=/usr/bin/gcc
cp "$ROOT/support/biscotti-compatible.mod" "$BUILD/compatible.mod"
cd "$ROOT/biscotti"
go build -mod=mod -modfile="$BUILD/compatible.mod" -o "$BUILD/DistSys" ./DistSys
