"""Edge efficiency analysis for all main models."""

import platform
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import psutil
import tensorflow as tf

from . import config
from . import metrics
from .utils import append_text_log, log_info, log_warning, write_text_log


def run_edge_efficiency(
    prepared: Dict,
    model_registry: Dict[str, Dict],
    proposed_bundle: Optional[Dict] = None,
) -> List[Dict]:
    """Profile edge efficiency for all main forecasting models."""
    _write_edge_environment()
    config.TFLITE_ERRORS_LOG.write_text("", encoding="utf-8")

    X_test = prepared["splits"]["test"]["X"]
    y_test = prepared["splits"]["test"]["y_raw"]
    results: List[Dict] = []

    for model_name, entry in model_registry.items():
        rows = _profile_model(model_name, entry, X_test, y_test)
        results.extend(rows)

    if proposed_bundle is not None and proposed_bundle.get("model") is not None:
        tflite_rows = _profile_proposed_tflite(proposed_bundle, X_test, y_test, results)
        results.extend(tflite_rows)

    df = metrics.results_to_dataframe(results, table_type="edge")
    metrics.save_results_table(df, config.EDGE_EFFICIENCY_TABLE)

    from .tflite_export_table import export_tflite_results_table

    export_tflite_results_table()
    return results


def _write_edge_environment() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    mem = psutil.virtual_memory()
    lines = [
        "Edge Environment Report",
        "=" * 50,
        f"Python version: {sys.version}",
        f"TensorFlow version: {tf.__version__}",
        f"Platform: {platform.platform()}",
        f"Processor: {platform.processor()}",
        f"CPU count: {psutil.cpu_count(logical=True)}",
        f"Total RAM (GB): {round(mem.total / (1024**3), 2)}",
        f"Available RAM (GB): {round(mem.available / (1024**3), 2)}",
        f"GPU detected: {len(gpus) > 0}",
    ]
    if gpus:
        lines.append(f"GPU devices: {gpus}")
    write_text_log(config.EDGE_ENVIRONMENT_LOG, "\n".join(lines))


def _profile_model(
    model_name: str,
    entry: Dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> List[Dict]:
    model_type = entry.get("model_type", "unknown")
    baseline_size = 0.0

    if model_type == "keras":
        model = entry["model"]
        model_path = entry.get("model_path")
        predict_fn = lambda x: model.predict(x, verbose=0).reshape(-1)
        version = "FP32"
        export_status = "KERAS"
        baseline_size = metrics.get_model_size_mb(model_path)
    elif model_type == "sklearn":
        model = entry["model"]
        model_path = entry.get("model_path")
        predict_fn = lambda x: model.predict(x.reshape(len(x), -1)).astype(np.float32)
        version = "SKLEARN"
        export_status = "SKLEARN"
        baseline_size = metrics.get_model_size_mb(model_path)
    elif model_type == "arima":
        return _profile_arima(model_name, entry, y_test)
    elif model_type == "analytical":
        predict_fn = entry.get("predict_fn")
        if predict_fn is None:
            return []
        version = "analytical"
        export_status = "N/A"
        baseline_size = 0.0
    else:
        return []

    return [_evaluate_edge_row(
        model_name, version, predict_fn, X_test, y_test,
        entry.get("model_path"), baseline_size, export_status,
        parameters=entry.get("result", {}).get("Parameters", 0),
    )]


def _profile_arima(model_name: str, entry: Dict, y_test: np.ndarray) -> List[Dict]:
    result = entry.get("result", {})
    y_pred = result.get("y_pred", y_test)
    model_path = entry.get("model_path")
    return [metrics.build_edge_row(
        model_name=model_name,
        model_version="ARIMA",
        y_true=y_test[: len(y_pred)],
        y_pred=y_pred,
        inference_stats={"mean": result.get("Inference Time (ms)", 0.0), "std": 0.0},
        model_size_mb=metrics.get_model_size_mb(model_path),
        parameters=result.get("Parameters", 0),
        memory_before_mb=0.0,
        memory_after_mb=0.0,
        size_reduction_pct=0.0,
        export_status="JOBLIB",
    )]


def _evaluate_edge_row(
    model_name: str,
    version: str,
    predict_fn: Callable,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_path: Optional[Path],
    baseline_size: float,
    export_status: str,
    parameters: int = 0,
) -> Dict:
    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)
    y_pred = np.asarray(predict_fn(X_test), dtype=np.float32).reshape(-1)
    mem_after = process.memory_info().rss / (1024 * 1024)
    inference_stats = metrics.measure_callable_inference_time_ms(predict_fn, X_test)
    size_mb = metrics.get_model_size_mb(model_path) if model_path else 0.0
    reduction = 0.0
    if baseline_size > 0 and version != "FP32":
        reduction = round((1 - size_mb / baseline_size) * 100.0, 2)

    return metrics.build_edge_row(
        model_name=model_name,
        model_version=version,
        y_true=y_test,
        y_pred=y_pred,
        inference_stats=inference_stats,
        model_size_mb=size_mb,
        parameters=parameters,
        memory_before_mb=mem_before,
        memory_after_mb=mem_after,
        size_reduction_pct=reduction,
        export_status=export_status,
    )


def _profile_proposed_tflite(
    proposed_bundle: Dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    existing_results: List[Dict],
) -> List[Dict]:
    model = proposed_bundle["model"]
    model_name = config.PROPOSED_MODEL_NAME
    fp32_rows = [r for r in existing_results if r.get("Model") == model_name]
    baseline_size = fp32_rows[0]["Model Size (MB)"] if fp32_rows else metrics.get_model_size_mb(
        proposed_bundle.get("model_path")
    )

    rows = []
    for label, opt in [
        ("FP32 TFLite", "fp32"),
        ("FP16 TFLite", "fp16"),
        ("Dynamic Quantized TFLite", "dynamic"),
    ]:
        path = config.MODELS_DIR / f"proposed_{opt}.tflite"
        predict_fn = _convert_and_build_predictor(model, path, opt)
        if predict_fn is None:
            rows.append(metrics.build_edge_row(
                model_name=model_name,
                model_version=label,
                y_true=y_test,
                y_pred=np.zeros_like(y_test),
                inference_stats={"mean": float("nan"), "std": float("nan")},
                model_size_mb=0.0,
                parameters=metrics.count_parameters(model),
                memory_before_mb=0.0,
                memory_after_mb=0.0,
                size_reduction_pct=0.0,
                export_status="FAILED",
            ))
            continue
        row = _evaluate_edge_row(
            model_name, label, predict_fn, X_test, y_test, path,
            baseline_size, "TFLite", metrics.count_parameters(model),
        )
        if baseline_size and row["Model Size (MB)"]:
            row["Size Reduction (%)"] = round(
                (1 - float(row["Model Size (MB)"]) / baseline_size) * 100.0, 2
            )
        rows.append(row)
    return rows


def _convert_and_build_predictor(model, output_path: Path, optimization: str):
    attempts = [{"select_tf_ops": False}, {"select_tf_ops": True}]
    last_error = None
    tflite_model = None

    for attempt in attempts:
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            if optimization == "fp16":
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_types = [tf.float16]
            elif optimization == "dynamic":
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
            if attempt["select_tf_ops"]:
                converter.target_spec.supported_ops = [
                    tf.lite.OpsSet.TFLITE_BUILTINS,
                    tf.lite.OpsSet.SELECT_TF_OPS,
                ]
                converter._experimental_lower_tensor_list_ops = False
            tflite_model = converter.convert()
            break
        except Exception as exc:
            last_error = exc

    if tflite_model is None:
        msg = f"TFLite conversion failed ({optimization}): {last_error}\n"
        log_warning(f"TFLite {optimization} export failed. See results/logs/tflite_export_errors.txt")
        append_text_log(config.TFLITE_ERRORS_LOG, msg)
        return None

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(tflite_model)
        interpreter = tf.lite.Interpreter(model_path=str(output_path))
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        def predict_fn(x: np.ndarray) -> np.ndarray:
            outputs = []
            for sample in x.astype(np.float32):
                interpreter.set_tensor(
                    input_details[0]["index"], np.expand_dims(sample, 0)
                )
                interpreter.invoke()
                pred = interpreter.get_tensor(output_details[0]["index"])
                outputs.append(float(np.asarray(pred).reshape(-1)[0]))
            return np.asarray(outputs, dtype=np.float32)

        return predict_fn
    except Exception as exc:
        append_text_log(config.TFLITE_ERRORS_LOG, f"TFLite runtime failed ({optimization}): {exc}\n")
        return None
