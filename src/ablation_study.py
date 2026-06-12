"""Ablation study for the proposed hybrid architecture."""

from typing import Dict, List

from . import config
from . import metrics
from .models_deep_learning import (
    MODEL_BUILDERS,
    compile_model,
    evaluate_keras_model,
    train_keras_model,
)
from .research_summary import generate_ablation_interpretation
from .utils import log_info


ABLATION_VARIANTS = [
    "Ablation: Without CNN",
    "Ablation: Without LSTM",
    "Ablation: Without Transformer",
    config.LEGACY_HYBRID_VARIANT,
]


def run_ablation_study(prepared: Dict) -> List[Dict]:
    """Train and evaluate all ablation variants."""
    results: List[Dict] = []
    input_shape = (prepared["lookback"], prepared["n_features"])
    splits = prepared["splits"]

    for variant_name in ABLATION_VARIANTS:
        log_info(f"Training {variant_name}...")
        safe_name = (
            variant_name.lower()
            .replace(" ", "_")
            .replace(":", "")
            .replace("-", "_")
        )
        model_path = config.MODELS_DIR / f"{safe_name}.keras"

        model = compile_model(MODEL_BUILDERS[variant_name](input_shape))
        model, _, training_time_s = train_keras_model(
            model=model,
            X_train=splits["train"]["X"],
            y_train=splits["train"]["y"],
            X_val=splits["val"]["X"],
            y_val=splits["val"]["y"],
            model_name=variant_name,
        )

        eval_row = evaluate_keras_model(
            model=model,
            model_name=variant_name,
            X_test=splits["test"]["X"],
            y_test=splits["test"]["y_raw"],
            model_path=model_path,
            training_time_s=training_time_s,
        )

        ablation_row = metrics.build_ablation_row(
            variant_name=variant_name,
            y_true=eval_row["y_true"],
            y_pred=eval_row["y_pred"],
            inference_time_ms={
                "mean": eval_row["Inference Time (ms)"],
                "std": eval_row.get("Inference Time Std (ms)", 0.0),
            },
            model_size_mb=eval_row["Model Size (MB)"],
            parameters=eval_row["Parameters"],
            training_time_s=eval_row["Training Time (s)"],
        )
        results.append(ablation_row)

    df = metrics.results_to_dataframe(results, table_type="ablation")
    metrics.save_results_table(df, config.ABLATION_TABLE)
    generate_ablation_interpretation(df)
    return results
