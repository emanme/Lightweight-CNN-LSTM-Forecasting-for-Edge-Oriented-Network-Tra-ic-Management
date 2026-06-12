"""Lookback sensitivity experiment."""

from typing import Dict, List

import pandas as pd

from . import config
from . import metrics
from .data_loader import load_dataset
from .models_deep_learning import (
    MODEL_BUILDERS,
    compile_model,
    evaluate_keras_model,
    train_keras_model,
)
from .preprocessing import prepare_data
from .simple_baselines import (
    evaluate_analytical_baseline,
    get_throughput_index,
    persistence_predict,
    rolling_mean_predict,
    tune_rolling_mean,
)
from .utils import log_info, log_step


LOOKBACK_MODELS = [
    "Persistence",
    "LSTM",
    "CNN-LSTM",
    "Transformer",
    config.PROPOSED_MODEL_NAME,
]


def run_lookback_sensitivity(df=None, target_col=None, feature_cols=None) -> List[Dict]:
    """Run lookback sensitivity across configured lookback values."""
    log_step("LB", "Running lookback sensitivity experiment...")

    if df is None:
        df, target_col, feature_cols, _ = load_dataset()

    results: List[Dict] = []

    for lookback in config.LOOKBACK_GRID:
        log_info(f"Lookback sensitivity: lookback={lookback}")
        prepared = prepare_data(df, target_col, feature_cols, lookback=lookback)
        splits = prepared["splits"]
        throughput_idx = get_throughput_index(prepared["feature_names"])

        # Persistence
        def persistence_fn(X):
            return persistence_predict(X, throughput_idx)

        p_result = evaluate_analytical_baseline(
            "Persistence", persistence_fn, splits["test"]["X"], splits["test"]["y_raw"]
        )
        results.append(_wrap_lookback_row(lookback, p_result))

        dl_map = {
            "LSTM": "LSTM",
            "CNN-LSTM": "CNN-LSTM",
            "Transformer": "Transformer",
            config.PROPOSED_MODEL_NAME: config.PROPOSED_MODEL_NAME,
        }

        for model_name, builder_key in dl_map.items():
            input_shape = (prepared["lookback"], prepared["n_features"])
            safe_name = builder_key.lower().replace(" ", "_").replace(":", "").replace("-", "_")
            model_path = config.MODELS_DIR / f"lookback_{lookback}_{safe_name}.keras"

            model = compile_model(MODEL_BUILDERS[builder_key](input_shape))
            model, _, training_time_s = train_keras_model(
                model=model,
                X_train=splits["train"]["X"],
                y_train=splits["train"]["y"],
                X_val=splits["val"]["X"],
                y_val=splits["val"]["y"],
                model_name=f"{model_name} (lookback={lookback})",
            )
            eval_row = evaluate_keras_model(
                model=model,
                model_name=model_name,
                X_test=splits["test"]["X"],
                y_test=splits["test"]["y_raw"],
                model_path=model_path,
                training_time_s=training_time_s,
            )
            results.append(_wrap_lookback_row(lookback, eval_row))

    df_out = pd.DataFrame([
        {
            "Lookback": r["lookback"],
            "Model": r["Model"],
            "RMSE": r["RMSE"],
            "MAE": r["MAE"],
            "R2": r["R2"],
            "Inference Time (ms)": r.get("Inference Time (ms)"),
        }
        for r in results
    ])
    metrics.save_results_table(df_out, config.LOOKBACK_SENSITIVITY_TABLE)
    return results


def _wrap_lookback_row(lookback: int, result: Dict) -> Dict:
    row = {k: v for k, v in result.items() if not k.startswith("y_")}
    row["lookback"] = lookback
    return row
