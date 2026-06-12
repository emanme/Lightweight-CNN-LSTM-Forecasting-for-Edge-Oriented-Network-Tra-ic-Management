"""Simple lightweight forecasting baselines."""

import time
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from . import config
from . import metrics
from .utils import log_info


def get_throughput_index(feature_names: List[str]) -> int:
    if config.THROUGHPUT_FEATURE in feature_names:
        return feature_names.index(config.THROUGHPUT_FEATURE)
    return -1


def extract_throughput_series(X: np.ndarray, throughput_idx: int) -> np.ndarray:
    if throughput_idx < 0:
        return X[:, -1, 0]
    return X[:, :, throughput_idx]


def persistence_predict(X: np.ndarray, throughput_idx: int) -> np.ndarray:
    series = extract_throughput_series(X, throughput_idx)
    return series[:, -1].astype(np.float32)


def rolling_mean_predict(X: np.ndarray, throughput_idx: int, window: int) -> np.ndarray:
    series = extract_throughput_series(X, throughput_idx)
    window = min(window, series.shape[1])
    return np.mean(series[:, -window:], axis=1).astype(np.float32)


def ema_predict(X: np.ndarray, throughput_idx: int, alpha: float) -> np.ndarray:
    series = extract_throughput_series(X, throughput_idx)
    preds = np.zeros(len(series), dtype=np.float32)
    for i, row in enumerate(series):
        value = row[0]
        for v in row[1:]:
            value = alpha * v + (1 - alpha) * value
        preds[i] = value
    return preds


def tune_rolling_mean(
    X_val: np.ndarray,
    y_val: np.ndarray,
    throughput_idx: int,
) -> Tuple[int, float]:
    best_window = config.ROLLING_WINDOWS[0]
    best_rmse = float("inf")
    for window in config.ROLLING_WINDOWS:
        preds = rolling_mean_predict(X_val, throughput_idx, window)
        score = metrics.rmse(y_val, preds)
        if score < best_rmse:
            best_rmse = score
            best_window = window
    return best_window, best_rmse


def tune_ema(
    X_val: np.ndarray,
    y_val: np.ndarray,
    throughput_idx: int,
) -> Tuple[float, float]:
    best_alpha = config.EMA_ALPHAS[0]
    best_rmse = float("inf")
    for alpha in config.EMA_ALPHAS:
        preds = ema_predict(X_val, throughput_idx, alpha)
        score = metrics.rmse(y_val, preds)
        if score < best_rmse:
            best_rmse = score
            best_alpha = alpha
    return best_alpha, best_rmse


def train_sklearn_baseline(
    model_name: str,
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_filename: str,
) -> Tuple[Dict, object]:
    log_info(f"Training {model_name} model...")
    start = time.perf_counter()
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)
    model.fit(X_train_flat, y_train)
    training_time_s = metrics.measure_training_time_s(start, time.perf_counter())

    model_path = config.MODELS_DIR / model_filename
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    def predict_fn(X: np.ndarray) -> np.ndarray:
        return model.predict(X.reshape(len(X), -1)).astype(np.float32)

    y_pred = predict_fn(X_test)
    inference_stats = metrics.measure_callable_inference_time_ms(predict_fn, X_test)

    result = metrics.build_result_row(
        model_name=model_name,
        y_true=y_test,
        y_pred=y_pred,
        inference_time_ms=inference_stats,
        model_size_mb=metrics.get_model_size_mb(model_path),
        parameters=getattr(model, "n_features_in_", 0) or 0,
        training_time_s=training_time_s,
        model_path=model_path,
    )
    log_info(f"{model_name} training completed.")
    return result, model


def evaluate_analytical_baseline(
    model_name: str,
    predict_fn,
    X_test: np.ndarray,
    y_test: np.ndarray,
    training_time_s: float = 0.0,
) -> Dict:
    log_info(f"Evaluating {model_name} baseline...")
    y_pred = predict_fn(X_test)
    inference_stats = metrics.measure_callable_inference_time_ms(predict_fn, X_test)
    return metrics.build_result_row(
        model_name=model_name,
        y_true=y_test,
        y_pred=y_pred,
        inference_time_ms=inference_stats,
        model_size_mb=0.0,
        parameters=0,
        training_time_s=training_time_s,
    )


def train_simple_baselines(prepared: Dict) -> Tuple[List[Dict], Dict[str, Dict], List[Dict]]:
    """Train and evaluate all simple baselines."""
    splits = prepared["splits"]
    throughput_idx = get_throughput_index(prepared["feature_names"])
    results: List[Dict] = []
    predictions: Dict[str, Dict] = {}
    selection_rows: List[Dict] = []

    # Persistence
    def persistence_fn(X):
        return persistence_predict(X, throughput_idx)

    persistence_result = evaluate_analytical_baseline(
        "Persistence", persistence_fn, splits["test"]["X"], splits["test"]["y_raw"]
    )
    results.append(persistence_result)
    predictions["Persistence"] = {
        "y_true": persistence_result["y_true"],
        "y_pred": persistence_result["y_pred"],
        "predict_fn": persistence_fn,
        "model_type": "analytical",
    }

    # Rolling Mean - tune on validation
    start = time.perf_counter()
    best_window, val_rmse = tune_rolling_mean(
        splits["val"]["X"], splits["val"]["y_raw"], throughput_idx
    )
    selection_rows.append({
        "baseline": "Rolling Mean",
        "selected_parameter": f"window={best_window}",
        "validation_rmse": round(val_rmse, 4),
    })

    def rolling_fn(X):
        return rolling_mean_predict(X, throughput_idx, best_window)

    rolling_result = evaluate_analytical_baseline(
        "Rolling Mean",
        rolling_fn,
        splits["test"]["X"],
        splits["test"]["y_raw"],
        training_time_s=metrics.measure_training_time_s(start, time.perf_counter()),
    )
    results.append(rolling_result)
    predictions["Rolling Mean"] = {
        "y_true": rolling_result["y_true"],
        "y_pred": rolling_result["y_pred"],
        "predict_fn": rolling_fn,
        "model_type": "analytical",
    }

    # EMA - tune on validation
    start = time.perf_counter()
    best_alpha, val_rmse_ema = tune_ema(
        splits["val"]["X"], splits["val"]["y_raw"], throughput_idx
    )
    selection_rows.append({
        "baseline": "EMA",
        "selected_parameter": f"alpha={best_alpha}",
        "validation_rmse": round(val_rmse_ema, 4),
    })

    def ema_fn(X):
        return ema_predict(X, throughput_idx, best_alpha)

    ema_result = evaluate_analytical_baseline(
        "EMA",
        ema_fn,
        splits["test"]["X"],
        splits["test"]["y_raw"],
        training_time_s=metrics.measure_training_time_s(start, time.perf_counter()),
    )
    results.append(ema_result)
    predictions["EMA"] = {
        "y_true": ema_result["y_true"],
        "y_pred": ema_result["y_pred"],
        "predict_fn": ema_fn,
        "model_type": "analytical",
    }

    # Ridge
    ridge_result, ridge_model = train_sklearn_baseline(
        "Ridge Regression",
        Ridge(alpha=config.RIDGE_ALPHA, random_state=config.SEED),
        splits["train"]["X"],
        splits["train"]["y_raw"],
        splits["test"]["X"],
        splits["test"]["y_raw"],
        "ridge_regression.joblib",
    )
    results.append(ridge_result)
    predictions["Ridge Regression"] = {
        "y_true": ridge_result["y_true"],
        "y_pred": ridge_result["y_pred"],
        "model": ridge_model,
        "model_type": "sklearn",
        "model_path": config.MODELS_DIR / "ridge_regression.joblib",
    }

    # Random Forest
    rf_result, rf_model = train_sklearn_baseline(
        "Random Forest",
        RandomForestRegressor(
            n_estimators=config.RF_N_ESTIMATORS,
            random_state=config.SEED,
            n_jobs=-1,
        ),
        splits["train"]["X"],
        splits["train"]["y_raw"],
        splits["test"]["X"],
        splits["test"]["y_raw"],
        "random_forest.joblib",
    )
    results.append(rf_result)
    predictions["Random Forest"] = {
        "y_true": rf_result["y_true"],
        "y_pred": rf_result["y_pred"],
        "model": rf_model,
        "model_type": "sklearn",
        "model_path": config.MODELS_DIR / "random_forest.joblib",
    }

    selection_df = pd.DataFrame(selection_rows)
    metrics.save_results_table(selection_df, config.BASELINE_SELECTION_TABLE)

    return results, predictions, selection_rows
