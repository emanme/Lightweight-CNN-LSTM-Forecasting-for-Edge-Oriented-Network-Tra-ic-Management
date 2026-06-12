"""Cross-day generalization: train on days 1-2, test on day 3."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import config
from . import metrics
from .data_loader import load_dataset
from .models_deep_learning import (
    MODEL_BUILDERS,
    compile_model,
    evaluate_keras_model,
    train_keras_model,
)
from .utils import log_info, log_step, set_seeds


CROSS_DAY_MODELS = ["CNN-LSTM", config.PROPOSED_MODEL_NAME, "LSTM"]


def _create_sequences(features: np.ndarray, target: np.ndarray, lookback: int, horizon: int):
    X, y, y_raw = [], [], []
    for idx in range(len(features) - lookback - horizon + 1):
        X.append(features[idx : idx + lookback])
        y.append(target[idx + lookback + horizon - 1])
        y_raw.append(target[idx + lookback + horizon - 1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), np.asarray(y_raw, dtype=np.float32)


def run_cross_day_eval() -> List[Dict]:
    """Train on 2024-12-21/22 and evaluate on 2024-12-23."""
    log_step("XDAY", "Running cross-day evaluation (train days 1-2, test day 3)...")
    set_seeds()
    df, target_col, feature_cols, _ = load_dataset()

    if "timestamp" not in df.columns:
        log_info("Cross-day eval skipped: timestamp column missing.")
        return []

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    test_date = df["date"].max()
    train_mask = df["date"] < test_date
    test_mask = df["date"] == test_date

    train_df = df.loc[train_mask]
    test_df = df.loc[test_mask]
    if len(train_df) < config.LOOKBACK + 100 or len(test_df) < config.LOOKBACK + 10:
        log_info("Cross-day eval skipped: insufficient rows per day split.")
        return []

    train_features = train_df[feature_cols].values.astype(np.float32)
    test_features = test_df[feature_cols].values.astype(np.float32)
    train_target = train_df[target_col].values.astype(np.float32)
    test_target = test_df[target_col].values.astype(np.float32)

    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(train_features).astype(np.float32)
    test_features_scaled = scaler.transform(test_features).astype(np.float32)

    val_size = max(1, int(len(train_features_scaled) * 0.15))
    X_train, y_train, _ = _create_sequences(
        train_features_scaled[:-val_size],
        train_target[:-val_size],
        config.LOOKBACK,
        config.HORIZON,
    )
    X_val, y_val, _ = _create_sequences(
        train_features_scaled[-val_size - config.LOOKBACK :],
        train_target[-val_size - config.LOOKBACK :],
        config.LOOKBACK,
        config.HORIZON,
    )
    X_test, _, y_test_raw = _create_sequences(
        test_features_scaled, test_target, config.LOOKBACK, config.HORIZON
    )

    input_shape = (config.LOOKBACK, len(feature_cols))
    results: List[Dict] = []

    for model_name in CROSS_DAY_MODELS:
        log_info(f"Cross-day training {model_name}...")
        safe_name = model_name.lower().replace(" ", "_").replace(":", "").replace("-", "_")
        model_path = config.MODELS_DIR / f"cross_day_{safe_name}.keras"

        model = compile_model(MODEL_BUILDERS[model_name](input_shape))
        model, _, training_time_s = train_keras_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            model_name=f"{model_name} (cross-day)",
        )
        eval_row = evaluate_keras_model(
            model,
            model_name=model_name,
            X_test=X_test,
            y_test=y_test_raw,
            model_path=model_path,
            training_time_s=training_time_s,
        )
        results.append(
            {
                "Model": model_name,
                "Train Days": "2024-12-21 to 2024-12-22",
                "Test Day": str(test_date),
                "RMSE": eval_row["RMSE"],
                "MAE": eval_row["MAE"],
                "R2": eval_row["R2"],
                "Test Sequences": len(X_test),
            }
        )

    metrics.save_results_table(pd.DataFrame(results), config.CROSS_DAY_TABLE)
    return results
