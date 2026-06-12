#!/usr/bin/env python3
"""Benchmark TFLite proposed model on physical edge hardware (Raspberry Pi / Orange Pi)."""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np


def _load_interpreter(model_path: Path):
    try:
        import tflite_runtime.interpreter as tflite  # type: ignore
    except ImportError:
        import tensorflow as tf

        tflite = tf.lite
    interpreter = tflite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter


def _read_ram_mb() -> str:
    try:
        with Path("/proc/meminfo").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return f"{kb / 1024:.1f}"
    except OSError:
        pass
    return "N/A"


def benchmark(
    model_path: Path,
    lookback: int,
    features: int,
    warmup: int,
    runs: int,
) -> tuple[float, float]:
    interpreter = _load_interpreter(model_path)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    sample = np.random.randn(1, lookback, features).astype(np.float32)

    for _ in range(warmup):
        interpreter.set_tensor(input_details[0]["index"], sample)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details[0]["index"])

    times_ms = []
    for _ in range(runs):
        start = time.perf_counter()
        interpreter.set_tensor(input_details[0]["index"], sample)
        interpreter.invoke()
        interpreter.get_tensor(output_details[0]["index"])
        times_ms.append((time.perf_counter() - start) * 1000.0)

    arr = np.asarray(times_ms)
    return float(np.mean(arr)), float(np.percentile(arr, 95))


def main() -> None:
    parser = argparse.ArgumentParser(description="Physical edge TFLite benchmark")
    parser.add_argument("--device-name", required=True, help="Human-readable device label")
    parser.add_argument("--model", default="proposed_fp32.tflite", help="Path to .tflite model")
    parser.add_argument("--model-label", default="Proposed CNN-LSTM")
    parser.add_argument("--format", default="FP32 TFLite")
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--features", type=int, default=21)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument(
        "--notes",
        default="Physical ARM board; measured with tflite-runtime or TensorFlow Lite",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}", file=sys.stderr)
        raise SystemExit(1)

    mean_ms, p95_ms = benchmark(
        model_path, args.lookback, args.features, args.warmup, args.runs
    )
    size_mb = model_path.stat().st_size / (1024 * 1024)
    ram_mb = _read_ram_mb()
    host = platform.platform()

    print("CSV row (append to results/tables/edge_device_benchmark_manual.csv):")
    print(
        f"{args.device_name},{args.model_label},{args.format},"
        f"{mean_ms:.4f},{p95_ms:.4f},{ram_mb},{size_mb:.4f},"
        f"{args.notes}; host={host}"
    )


if __name__ == "__main__":
    main()
