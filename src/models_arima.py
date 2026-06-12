"""ARIMA baseline model training and evaluation."""

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np

from . import config
from . import metrics
from .preprocessing import align_arima_predictions
from .utils import log_info, log_warning


def train_and_evaluate_arima(prepared: Dict) -> Optional[Dict]:
    """
    Train an ARIMA model on the training target series and evaluate on test.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError as exc:
        log_warning(f"statsmodels is not available for ARIMA: {exc}")
        return None

    target_series = prepared["target_series"]["full"]
    train_end = prepared["target_series"]["train_end"]
    val_end = prepared["target_series"]["val_end"]

    fit_series = target_series[:val_end]
    test_series = target_series[val_end:]

    if len(fit_series) < 20 or len(test_series) < 5:
        log_warning("ARIMA skipped: target series is too short.")
        return None

    model_path = config.MODELS_DIR / "arima_model.joblib"
    log_info("Training ARIMA model...")
    train_start = time.perf_counter()

    try:
        model = ARIMA(fit_series, order=config.ARIMA_ORDER)
        fitted = model.fit()
        joblib.dump(fitted, model_path)
        training_time_s = metrics.measure_training_time_s(train_start, time.perf_counter())
        log_info("ARIMA training completed.")
    except Exception as exc:
        log_warning(f"ARIMA training failed: {exc}")
        return None

    try:
        y_pred, inference_time_ms = _forecast_test_series(fitted, len(test_series))
    except Exception as exc:
        log_warning(f"ARIMA forecasting failed: {exc}")
        return None

    y_true_dl = prepared["splits"]["test"]["y_raw"]
    offset = config.LOOKBACK + config.HORIZON - 1
    y_pred = y_pred[offset : offset + len(y_true_dl)]
    y_pred_aligned, y_true_aligned = align_arima_predictions(y_pred, y_true_dl)

    result = metrics.build_result_row(
        model_name="ARIMA",
        y_true=y_true_aligned,
        y_pred=y_pred_aligned,
        inference_time_ms={"mean": inference_time_ms, "std": 0.0},
        model_size_mb=metrics.get_model_size_mb(model_path),
        parameters=metrics.count_parameters(fitted),
        training_time_s=training_time_s,
        model_path=model_path,
    )
    return result


def _forecast_test_series(fitted_model, test_length: int) -> Tuple[np.ndarray, float]:
    """Forecast the test horizon and measure inference time."""
    start = time.perf_counter()
    forecast = fitted_model.forecast(steps=test_length)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    predictions = np.asarray(forecast, dtype=np.float32).reshape(-1)
    per_sample_ms = elapsed_ms / max(test_length, 1)
    return predictions, round(per_sample_ms, 4)
