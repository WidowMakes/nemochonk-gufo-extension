#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <input-mxfp4-mtp.gguf> <output-mxfp4-q8_0-mtp.gguf> [--threads N] [--dry-run]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${NEMOCHONK_QUANT_BUILD_DIR:-/tmp/nemochonk-quant-build}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "${BUILD_DIR}" --target nemochonk-quantize-q8_0 -j"$(nproc)" >/dev/null

exec "${BUILD_DIR}/nemochonk-quantize-q8_0" "$@"
