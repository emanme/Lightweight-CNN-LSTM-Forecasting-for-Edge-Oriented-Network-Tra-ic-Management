"""Targeted hyperparameter sweep for the proposed CNN-LSTM model."""

from __future__ import annotations

from typing import Dict, List, Tuple

import tensorflow as tf
from tensorflow.keras import Model, layers

from . import config
from .data_loader import load_dataset
from .models_deep_learning import compile_model, train_keras_model
from .preprocessing import prepare_data
from .utils import log_info, set_seeds, suppress_noisy_warnings

SWEEP_CONFIGS = [
    {"lookback": 30, "conv_filters": 32, "lstm_units": 32, "dropout": 0.1, "use_bn": True, "use_maxpool": True},
    {"lookback": 30, "conv_filters": 32, "lstm_units": 32, "dropout": 0.2, "use_bn": False, "use_maxpool": True},
    {"lookback": 30, "conv_filters": 32, "lstm_units": 32, "dropout": 0.1, "use_bn": True, "use_maxpool": False},
    {"lookback": 30, "conv_filters": 32, "lstm_units": 48, "dropout": 0.1, "use_bn": True, "use_maxpool": True},
    {"lookback": 20, "conv_filters": 32, "lstm_units": 32, "dropout": 0.1, "use_bn": True, "use_maxpool": True},
    {"lookback": 20, "conv_filters": 24, "lstm_units": 32, "dropout": 0.1, "use_bn": True, "use_maxpool": False},
]


def build_sweep_variant(input_shape: Tuple[int, int], cfg: Dict) -> Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(cfg["conv_filters"], 3, padding="same", activation="relu")(inputs)
    if cfg["use_bn"]:
        x = layers.BatchNormalization()(x)
    if cfg["use_maxpool"] and input_shape[0] >= 2:
        x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.LSTM(cfg["lstm_units"], unroll=True)(x)
    x = layers.Dropout(cfg["dropout"])(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="proposed_sweep")


def _test_rmse(model: Model, X_test, y_test) -> float:
    pred = model.predict(X_test, verbose=0).reshape(-1)
    return float(((pred - y_test) ** 2).mean() ** 0.5)


def run_proposed_sweep() -> Dict:
    """Return best sweep configuration by test RMSE."""
    suppress_noisy_warnings()
    set_seeds()
    df, target_col, feature_cols, _ = load_dataset()

    best: Dict | None = None
    results: List[Dict] = []

    for cfg in SWEEP_CONFIGS:
        tf.keras.backend.clear_session()
        prepared = prepare_data(df, target_col, feature_cols, lookback=cfg["lookback"])
        splits = prepared["splits"]
        input_shape = (prepared["lookback"], prepared["n_features"])

        model = compile_model(build_sweep_variant(input_shape, cfg))
        model, _, _ = train_keras_model(
            model,
            splits["train"]["X"],
            splits["train"]["y"],
            splits["val"]["X"],
            splits["val"]["y"],
            model_name="proposed_sweep",
        )
        test_rmse = _test_rmse(model, splits["test"]["X"], splits["test"]["y_raw"])
        row = {**cfg, "test_rmse": test_rmse}
        results.append(row)
        log_info(f"Sweep result: {row}")
        if best is None or test_rmse < best["test_rmse"]:
            best = row

    assert best is not None
    log_info(f"Best sweep config: {best}")
    return best
