"""Multi-seed stability experiment for key deep learning models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config
from . import metrics
from .models_deep_learning import (
    MODEL_BUILDERS,
    compile_model,
    evaluate_keras_model,
    train_keras_model,
)
from .utils import log_info, log_step, set_seeds


SEED_MODELS = ["LSTM", "CNN-LSTM", config.PROPOSED_MODEL_NAME]
PREDICTIONS_DIR = config.LOGS_DIR / "seed_predictions"


def run_seed_stability(prepared: Dict, seeds: List[int] | None = None) -> List[Dict]:
    """Train key models across multiple seeds and aggregate stability metrics."""
    seeds = seeds or list(config.STABILITY_SEEDS)
    log_step("SEED", f"Running seed stability across {len(seeds)} seeds...")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    results: List[Dict] = []
    splits = prepared["splits"]
    input_shape = (prepared["lookback"], prepared["n_features"])

    for seed in seeds:
        set_seeds(seed)
        for model_name in SEED_MODELS:
            log_info(f"Seed {seed}: training {model_name}...")
            train_name = f"{model_name} (seed={seed})"
            safe_name = (
                train_name.lower()
                .replace(" ", "_")
                .replace(":", "")
                .replace("-", "_")
            )
            model_path = config.MODELS_DIR / f"{safe_name}.keras"

            model = compile_model(MODEL_BUILDERS[model_name](input_shape))
            model, _, training_time_s = train_keras_model(
                model=model,
                X_train=splits["train"]["X"],
                y_train=splits["train"]["y"],
                X_val=splits["val"]["X"],
                y_val=splits["val"]["y"],
                model_name=train_name,
            )
            eval_row = evaluate_keras_model(
                model=model,
                model_name=model_name,
                X_test=splits["test"]["X"],
                y_test=splits["test"]["y_raw"],
                model_path=model_path,
                training_time_s=training_time_s,
            )

            pred_path = PREDICTIONS_DIR / f"{safe_name}.json"
            pred_path.write_text(
                json.dumps(
                    {
                        "seed": seed,
                        "model": model_name,
                        "y_true": eval_row["y_true"].tolist(),
                        "y_pred": eval_row["y_pred"].tolist(),
                    }
                ),
                encoding="utf-8",
            )

            results.append(
                {
                    "Seed": seed,
                    "Model": model_name,
                    "RMSE": eval_row["RMSE"],
                    "MAE": eval_row["MAE"],
                    "R2": eval_row["R2"],
                    "Inference Time (ms)": eval_row["Inference Time (ms)"],
                }
            )

    df = pd.DataFrame(results)
    metrics.save_results_table(df, config.SEED_STABILITY_TABLE)

    summary_rows = []
    for model_name in SEED_MODELS:
        subset = df[df["Model"] == model_name]
        summary_rows.append(
            {
                "Model": model_name,
                "RMSE Mean": round(subset["RMSE"].mean(), 4),
                "RMSE Std": round(subset["RMSE"].std(ddof=0), 4),
                "MAE Mean": round(subset["MAE"].mean(), 4),
                "MAE Std": round(subset["MAE"].std(ddof=0), 4),
                "Seeds": len(subset),
            }
        )
    metrics.save_results_table(
        pd.DataFrame(summary_rows), config.SEED_STABILITY_SUMMARY_TABLE
    )
    return results
