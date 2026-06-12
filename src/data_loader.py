"""Dataset loading and column detection."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config
from .dataset_audit import count_missing_values
from .utils import log_info, log_warning


def load_dataset() -> Tuple[pd.DataFrame, str, List[str], Dict]:
    """Load the primary traffic time-series CSV."""
    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            "ERROR: data/traffic_timeseries.csv not found. "
            "Please copy your generated traffic_timeseries.csv into the data folder."
        )
    return load_dataset_from_path(config.DATA_PATH)


def load_dataset_from_path(path) -> Tuple[pd.DataFrame, str, List[str], Dict]:
    """
    Load a traffic time-series CSV and prepare feature/target columns.

    Returns:
        dataframe, target_column, feature_columns, load_metadata
    """
    csv_path = Path(path) if not isinstance(path, Path) else path
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df_raw = pd.read_csv(csv_path)
    df = df_raw.copy()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp").reset_index(drop=True)

    target_col = _select_target_column(df.columns)
    feature_cols = _select_feature_columns(df.columns, target_col)

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    before_rows = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    missing_before = count_missing_values(df, feature_cols)
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    missing_after = count_missing_values(df, feature_cols)
    dropped = before_rows - len(df)

    if dropped > 0:
        log_info(f"Dropped {dropped} rows with invalid target values.")

    if len(df) < config.MIN_ROWS_FOR_DL:
        log_warning(
            "Dataset may be too small for reliable deep learning benchmarking. "
            "Results should be interpreted as preliminary."
        )

    log_info("Dataset loaded successfully.")
    log_info(f"Selected target column: {target_col}")
    log_info(f"Number of selected features: {len(feature_cols)}")

    metadata = {
        "rows_removed": dropped,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "df_raw_rows": len(df_raw),
    }

    return df, target_col, feature_cols, metadata


def _select_target_column(columns: pd.Index) -> str:
    if config.PRIMARY_TARGET in columns:
        return config.PRIMARY_TARGET
    if config.FALLBACK_TARGET in columns:
        log_warning(
            f"{config.PRIMARY_TARGET} not found. Using {config.FALLBACK_TARGET} as target."
        )
        return config.FALLBACK_TARGET
    raise ValueError(
        "No valid target column found. Expected "
        f"{config.PRIMARY_TARGET} or {config.FALLBACK_TARGET}."
    )


def _select_feature_columns(columns: pd.Index, target_col: str) -> List[str]:
    exclude = {
        target_col,
        "timestamp",
        "target_next_bytes",
        "unique_src_macs",
        "unique_dst_macs",
        "other_ratio",
    }
    available = [col for col in config.PREFERRED_FEATURE_COLUMNS if col in columns]

    if not available:
        raise ValueError("No usable feature columns were found in the dataset.")

    missing = [col for col in config.PREFERRED_FEATURE_COLUMNS if col not in columns]
    if missing:
        log_info(f"Missing optional columns ignored: {', '.join(missing)}")

    return available


def summarize_dataset(df: pd.DataFrame, target_col: str, feature_cols: List[str]) -> Dict:
    return {
        "rows": len(df),
        "features": len(feature_cols),
        "target": target_col,
        "feature_names": feature_cols,
    }
