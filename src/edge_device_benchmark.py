"""Edge-device inference benchmark (TFLite) with workstation baseline."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import tensorflow as tf

from . import config
from .utils import log_info, log_step


def _benchmark_tflite(model_path: Path, X_sample: np.ndarray, runs: int = 100) -> Dict:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    sample = np.expand_dims(X_sample.astype(np.float32), 0)

    for _ in range(10):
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
    return {
        "Mean ms": round(float(np.mean(arr)), 4),
        "p95 ms": round(float(np.percentile(arr, 95)), 4),
    }


def _ensure_manual_template(size_mb: float) -> None:
    manual_path = config.EDGE_DEVICE_MANUAL_TABLE
    if manual_path.exists():
        return
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Device": device,
                "Model": config.PROPOSED_MODEL_NAME,
                "Format": "FP32 TFLite",
                "Mean ms": "",
                "p95 ms": "",
                "RAM MB": "",
                "Size MB": round(size_mb, 4),
                "Notes": "Fill via scripts/benchmark_tflite_physical.py on physical hardware",
            }
            for device in config.PHYSICAL_EDGE_DEVICES
        ]
    ).to_csv(manual_path, index=False)
    log_info(f"Created manual benchmark template: {manual_path}")


def _physical_rows_complete(manual: pd.DataFrame) -> bool:
    if manual.empty:
        return False
    for device in config.PHYSICAL_EDGE_DEVICES:
        match = manual.loc[manual["Device"] == device]
        if match.empty:
            return False
        mean_val = match.iloc[0].get("Mean ms")
        if pd.isna(mean_val) or str(mean_val).strip() == "":
            return False
    return True


def run_edge_device_benchmark(prepared: Dict) -> List[Dict]:
    """Benchmark TFLite proposed model; merge physical rows for paper table."""
    log_step("EDGEHW", "Running edge-device TFLite benchmark...")
    rows: List[Dict] = []
    paper_rows: List[Dict] = []

    tflite_fp32 = config.MODELS_DIR / "proposed_fp32.tflite"
    if not tflite_fp32.exists():
        log_info("Edge device benchmark skipped: proposed_fp32.tflite not found.")
        return rows

    X_test = prepared["splits"]["test"]["X"]
    sample = X_test[0]
    stats = _benchmark_tflite(tflite_fp32, sample)
    size_mb = tflite_fp32.stat().st_size / (1024 * 1024)

    _ensure_manual_template(size_mb)

    rows.append(
        {
            "Device": f"Workstation ({platform.system()} {platform.machine()})",
            "Model": config.PROPOSED_MODEL_NAME,
            "Format": "FP32 TFLite",
            "Mean ms": stats["Mean ms"],
            "p95 ms": stats["p95 ms"],
            "RAM MB": "N/A",
            "Size MB": round(size_mb, 4),
            "Notes": "Development reference only; not a physical edge node",
        }
    )

    manual_path = config.EDGE_DEVICE_MANUAL_TABLE
    if manual_path.exists():
        manual = pd.read_csv(manual_path)
        for _, r in manual.iterrows():
            if pd.notna(r.get("Mean ms")) and str(r.get("Mean ms")).strip():
                row = r.to_dict()
                rows.append(row)
                if "Workstation" not in str(row.get("Device", "")):
                    paper_rows.append(row)

    manual_df = pd.read_csv(manual_path)
    if _physical_rows_complete(manual_df):
        log_info("Both physical edge devices have benchmark rows; paper table will use physical data only.")
        output_rows = paper_rows
    else:
        log_info(
            "Physical edge benchmark incomplete; saving workstation reference only (not for manuscript). "
            f"Fill {manual_path} for: {', '.join(config.PHYSICAL_EDGE_DEVICES)}"
        )
        output_rows = [rows[0]] if rows else []

    metrics_df = pd.DataFrame(output_rows)
    from . import metrics

    metrics.save_results_table(metrics_df, config.EDGE_DEVICE_TABLE)
    return rows
