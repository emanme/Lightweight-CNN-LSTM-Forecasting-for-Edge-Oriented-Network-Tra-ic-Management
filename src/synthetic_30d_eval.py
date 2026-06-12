"""Evaluate deep models on the 30-day synthetic extension corpus."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from . import config
from . import metrics
from .data_loader import load_dataset_from_path, summarize_dataset
from .models_deep_learning import MODEL_BUILDERS, compile_model, evaluate_keras_model, train_keras_model
from .preprocessing import prepare_data
from .synthetic_dataset import generate_synthetic_30d
from .utils import log_info, log_step, set_seeds


SYNTHETIC_MODELS = ["LSTM", "CNN-LSTM", config.PROPOSED_MODEL_NAME]


def _write_dataset_summary(df: pd.DataFrame, target_col: str, feature_cols: List[str], metadata: Dict) -> None:
    row = {
        "dataset": "synthetic_30d",
        "total_rows": len(df),
        "feature_columns_used": len(feature_cols),
        "target_column": target_col,
        "timestamp_start": str(df["timestamp"].min()),
        "timestamp_end": str(df["timestamp"].max()),
        "source_rows": metadata.get("source_rows"),
        "source_calendar_days": metadata.get("source_calendar_days"),
        "synthetic_days": metadata.get("synthetic_days"),
        "noise_std": metadata.get("noise_std"),
        "method": metadata.get("method"),
        "is_synthetic": True,
        "throughput_mean_mbps": round(float(df["throughput_mbps"].mean()), 4),
        "throughput_median_mbps": round(float(df["throughput_mbps"].median()), 4),
    }
    metrics.save_results_table(pd.DataFrame([row]), config.SYNTHETIC_30D_SUMMARY_TABLE)


def run_synthetic_30d_eval(force_regenerate: bool = False) -> List[Dict]:
    """Generate synthetic 30-day CSV (if needed) and train/evaluate subset models."""
    log_step("SYNTH30", "Running 30-day synthetic extension evaluation...")
    set_seeds()

    if not config.DATA_PATH.exists():
        raise FileNotFoundError("Primary dataset required to build synthetic extension.")

    metadata = generate_synthetic_30d(force=force_regenerate)
    df, target_col, feature_cols, _ = load_dataset_from_path(config.SYNTHETIC_30D_PATH)
    _write_dataset_summary(df, target_col, feature_cols, metadata)

    summary = summarize_dataset(df, target_col, feature_cols)
    log_info(
        f"Synthetic corpus: {summary['rows']:,} rows, "
        f"{metadata['synthetic_timestamp_start'][:10]} to "
        f"{metadata['synthetic_timestamp_end'][:10]}."
    )

    prepared = prepare_data(df, target_col, feature_cols)
    splits = prepared["splits"]
    input_shape = (prepared["lookback"], prepared["n_features"])
    results: List[Dict] = []

    for model_name in SYNTHETIC_MODELS:
        log_info(f"Synthetic 30d training {model_name}...")
        safe_name = model_name.lower().replace(" ", "_").replace("-", "_")
        model_path = config.MODELS_DIR / f"synthetic30d_{safe_name}.keras"

        model = compile_model(MODEL_BUILDERS[model_name](input_shape))
        model, _, training_time_s = train_keras_model(
            model,
            splits["train"]["X"],
            splits["train"]["y"],
            splits["val"]["X"],
            splits["val"]["y"],
            model_name=f"{model_name} (synthetic 30d)",
        )
        eval_row = evaluate_keras_model(
            model,
            model_name=model_name,
            X_test=splits["test"]["X"],
            y_test=splits["test"]["y_raw"],
            model_path=model_path,
            training_time_s=training_time_s,
        )
        results.append(
            {
                "Model": model_name,
                "Dataset": "synthetic_30d",
                "RMSE": eval_row["RMSE"],
                "MAE": eval_row["MAE"],
                "R2": eval_row["R2"],
                "Train Sequences": len(splits["train"]["X"]),
                "Test Sequences": len(splits["test"]["X"]),
            }
        )

    metrics.save_results_table(pd.DataFrame(results), config.SYNTHETIC_30D_RESULTS_TABLE)
    log_info(f"Synthetic 30d results saved to {config.SYNTHETIC_30D_RESULTS_TABLE}")
    return results
