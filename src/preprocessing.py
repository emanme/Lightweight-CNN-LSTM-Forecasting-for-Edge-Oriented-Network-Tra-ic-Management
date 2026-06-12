"""Feature scaling, chronological splitting, and sequence creation."""

from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config


def prepare_data(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    lookback: int = None,
    horizon: int = None,
) -> Dict:
    """Prepare train/validation/test splits and deep-learning sequences."""
    lookback = lookback if lookback is not None else config.LOOKBACK
    horizon = horizon if horizon is not None else config.HORIZON

    features = df[feature_cols].values.astype(np.float32)
    target = df[target_col].values.astype(np.float32)

    n_rows = len(df)
    train_end = int(n_rows * config.TRAIN_RATIO)
    val_end = train_end + int(n_rows * config.VAL_RATIO)

    train_features = features[:train_end]
    val_features = features[train_end:val_end]
    test_features = features[val_end:]

    train_target = target[:train_end]
    val_target = target[train_end:val_end]
    test_target = target[val_end:]

    scaler = _build_scaler()
    scaler.fit(train_features)

    train_features_scaled = scaler.transform(train_features).astype(np.float32)
    val_features_scaled = scaler.transform(val_features).astype(np.float32)
    test_features_scaled = scaler.transform(test_features).astype(np.float32)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, config.MODELS_DIR / "feature_scaler.joblib")

    X_train, y_train, y_train_raw = _create_sequences(
        train_features_scaled, train_target, lookback, horizon
    )
    X_val, y_val, y_val_raw = _create_sequences(
        val_features_scaled, val_target, lookback, horizon
    )
    X_test, y_test, y_test_raw = _create_sequences(
        test_features_scaled, test_target, lookback, horizon
    )

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            "Dataset is too small to create supervised sequences. "
            "More PCAP data is needed to reach lookback + horizon requirements."
        )

    print(
        f"  Sequence shapes -> train: {X_train.shape}, "
        f"val: {X_val.shape}, test: {X_test.shape}"
    )

    return {
        "splits": {
            "train": {"X": X_train, "y": y_train, "y_raw": y_train_raw},
            "val": {"X": X_val, "y": y_val, "y_raw": y_val_raw},
            "test": {"X": X_test, "y": y_test, "y_raw": y_test_raw},
        },
        "target_series": {
            "full": target,
            "train_end": train_end,
            "val_end": val_end,
            "test_start": val_end,
        },
        "feature_names": feature_cols,
        "target_col": target_col,
        "scaler": scaler,
        "n_features": len(feature_cols),
        "lookback": lookback,
        "horizon": horizon,
    }


def _build_scaler():
    if config.SCALER_TYPE.lower() == "minmax":
        return MinMaxScaler()
    return StandardScaler()


def _create_sequences(
    features: np.ndarray,
    target: np.ndarray,
    lookback: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
  Create supervised sequences from scaled features and raw targets.

    Each sample uses `lookback` past windows to predict the target at
    `lookback + horizon - 1` offset within the split segment.
    """
    X_list: List[np.ndarray] = []
    y_list: List[float] = []
    y_raw_list: List[float] = []

    max_start = len(features) - lookback - horizon + 1
    for start in range(max_start):
        end = start + lookback
        target_index = end + horizon - 1
        X_list.append(features[start:end])
        y_list.append(target[target_index])
        y_raw_list.append(target[target_index])

    if not X_list:
        return (
            np.empty((0, lookback, features.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(y_raw_list, dtype=np.float32),
    )


def align_arima_predictions(
    arima_preds: np.ndarray,
    dl_test_targets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align ARIMA and deep-learning test arrays to the same length."""
    min_len = min(len(arima_preds), len(dl_test_targets))
    if len(arima_preds) != len(dl_test_targets):
        print(
            f"  Note: aligned ARIMA/DL test lengths to {min_len} samples "
            f"(ARIMA={len(arima_preds)}, DL={len(dl_test_targets)})."
        )
    return arima_preds[:min_len], dl_test_targets[:min_len]
