"""Evaluation metrics and model benchmarking helpers."""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

from . import config


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-8
    if not np.any(mask):
        return float("nan")
    return float(np.mean(2.0 * np.abs(y_pred[mask] - y_true[mask]) / denom[mask]) * 100.0)


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    total = np.sum(np.abs(y_true))
    if total <= 1e-8:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / total * 100.0)


def median_ae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(median_absolute_error(y_true, y_pred))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    score = r2_score(y_true, y_pred)
    if np.isnan(score) or np.isinf(score):
        return float("nan")
    return float(score)


def safe_metric(value: float, decimals: int = 4) -> Any:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return np.nan
    return round(float(value), decimals)


def get_model_size_mb(path: Optional[Union[str, Path]]) -> float:
    if path is None:
        return 0.0
    file_path = Path(path)
    if not file_path.exists():
        return 0.0
    return round(file_path.stat().st_size / (1024 * 1024), 4)


def count_parameters(model: Any) -> int:
    if model is None:
        return 0
    if hasattr(model, "count_params"):
        return int(model.count_params())
    if hasattr(model, "n_features_in_"):
        return 0
    if hasattr(model, "params"):
        return int(len(model.params))
    return 0


def measure_training_time_s(start: float, end: float) -> float:
    return round(end - start, 4)


def measure_keras_inference_time_ms(model: Any, X: np.ndarray) -> Dict[str, float]:
    """Measure mean and std inference time per sample for a Keras model."""
    if len(X) == 0:
        return {"mean": 0.0, "std": 0.0}

    batch_size = min(config.BATCH_SIZE, len(X))
    for _ in range(config.EDGE_WARMUP_RUNS):
        model.predict(X[:batch_size], verbose=0)

    timings = []
    for _ in range(config.EDGE_TIMED_RUNS):
        start = time.perf_counter()
        model.predict(X, batch_size=batch_size, verbose=0)
        timings.append((time.perf_counter() - start) * 1000.0 / len(X))

    return {
        "mean": round(float(np.mean(timings)), 4),
        "std": round(float(np.std(timings)), 4),
    }


def measure_callable_inference_time_ms(predict_fn: Any, X: np.ndarray) -> Dict[str, float]:
    """Measure mean and std inference time per sample for a callable predictor."""
    if len(X) == 0:
        return {"mean": 0.0, "std": 0.0}

    batch_size = min(config.BATCH_SIZE, len(X))
    for _ in range(config.EDGE_WARMUP_RUNS):
        predict_fn(X[: min(batch_size, len(X))])

    timings = []
    for _ in range(config.EDGE_TIMED_RUNS):
        start = time.perf_counter()
        predict_fn(X)
        timings.append((time.perf_counter() - start) * 1000.0 / len(X))

    return {
        "mean": round(float(np.mean(timings)), 4),
        "std": round(float(np.std(timings)), 4),
    }


def build_result_row(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inference_time_ms: Union[float, Dict[str, float]],
    model_size_mb: float,
    parameters: int,
    training_time_s: float = 0.0,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if isinstance(inference_time_ms, dict):
        inf_mean = inference_time_ms["mean"]
        inf_std = inference_time_ms.get("std", 0.0)
    else:
        inf_mean = inference_time_ms
        inf_std = 0.0

    row = {
        "Model": model_name,
        "MAE": safe_metric(mae(y_true, y_pred)),
        "RMSE": safe_metric(rmse(y_true, y_pred)),
        "MAPE": safe_metric(mape(y_true, y_pred)),
        "SMAPE": safe_metric(smape(y_true, y_pred)),
        "WAPE": safe_metric(wape(y_true, y_pred)),
        "Median AE": safe_metric(median_ae(y_true, y_pred)),
        "R2": safe_metric(r2(y_true, y_pred)),
        "Inference Time (ms)": safe_metric(inf_mean),
        "Inference Time Std (ms)": safe_metric(inf_std),
        "Model Size (MB)": safe_metric(model_size_mb, decimals=4),
        "Parameters": int(parameters),
        "Training Time (s)": safe_metric(training_time_s),
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    }
    if model_path is not None:
        row["model_path"] = model_path
    return row


def build_ablation_row(
    variant_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inference_time_ms: Union[float, Dict[str, float]],
    model_size_mb: float,
    parameters: int,
    training_time_s: float = 0.0,
) -> Dict[str, Any]:
    row = build_result_row(
        variant_name,
        y_true,
        y_pred,
        inference_time_ms,
        model_size_mb,
        parameters,
        training_time_s,
    )
    row["Variant"] = variant_name
    del row["Model"]
    return row


def build_edge_row(
    model_name: str,
    model_version: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inference_stats: Dict[str, float],
    model_size_mb: float,
    parameters: int,
    memory_before_mb: float,
    memory_after_mb: float,
    size_reduction_pct: float,
    export_status: str,
) -> Dict[str, Any]:
    return {
        "Model": model_name,
        "Model Version": model_version,
        "MAE": safe_metric(mae(y_true, y_pred)),
        "RMSE": safe_metric(rmse(y_true, y_pred)),
        "R2": safe_metric(r2(y_true, y_pred)),
        "Inference Time Mean (ms)": safe_metric(inference_stats["mean"]),
        "Inference Time Std (ms)": safe_metric(inference_stats.get("std", 0.0)),
        "Model Size (MB)": safe_metric(model_size_mb, decimals=4),
        "Parameters": int(parameters),
        "Memory Usage Before (MB)": safe_metric(memory_before_mb, decimals=2),
        "Memory Usage After (MB)": safe_metric(memory_after_mb, decimals=2),
        "Size Reduction (%)": safe_metric(size_reduction_pct, decimals=2),
        "Export Status": export_status,
    }


def results_to_dataframe(rows: List[Dict[str, Any]], table_type: str = "forecast") -> pd.DataFrame:
    cleaned = []
    for row in rows:
        if row is None:
            continue
        cleaned.append({k: v for k, v in row.items() if not k.startswith("y_") and k != "model_path"})

    df = pd.DataFrame(cleaned)

    column_map = {
        "forecast": [
            "Model", "MAE", "RMSE", "MAPE", "SMAPE", "WAPE", "Median AE", "R2",
            "Inference Time (ms)", "Inference Time Std (ms)", "Model Size (MB)",
            "Parameters", "Training Time (s)",
        ],
        "ablation": [
            "Variant", "MAE", "RMSE", "MAPE", "SMAPE", "WAPE", "Median AE", "R2",
            "Inference Time (ms)", "Inference Time Std (ms)", "Model Size (MB)",
            "Parameters", "Training Time (s)",
        ],
        "edge": [
            "Model", "Model Version", "MAE", "RMSE", "R2",
            "Inference Time Mean (ms)", "Inference Time Std (ms)",
            "Model Size (MB)", "Parameters",
            "Memory Usage Before (MB)", "Memory Usage After (MB)",
            "Size Reduction (%)", "Export Status",
        ],
        "simulation": [
            "Scenario", "Avg Latency ms", "Packet Loss %", "Jitter ms",
            "Throughput Mbps", "Congestion Score",
        ],
    }

    columns = column_map.get(table_type, list(df.columns))
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan

    return df[columns]


def save_results_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log_info(f"Saved table: {path}")


def log_info(message: str) -> None:
    print(f"[INFO] {message}", flush=True)
