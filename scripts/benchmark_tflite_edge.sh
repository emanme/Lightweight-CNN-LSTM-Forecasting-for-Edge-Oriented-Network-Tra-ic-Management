#!/usr/bin/env bash
# Wrapper for physical edge TFLite benchmark.
# See docs/edge_device_benchmark.md for full setup on Raspberry Pi / Orange Pi.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$SCRIPT_DIR/benchmark_tflite_physical.py" "$@"
