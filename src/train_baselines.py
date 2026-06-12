"""Train and evaluate baseline forecasting models."""

from typing import Dict, List, Optional, Tuple

from . import config
from .models_arima import train_and_evaluate_arima
from .models_deep_learning import (
    MODEL_BUILDERS,
    compile_model,
    evaluate_keras_model,
    train_keras_model,
)
from .simple_baselines import train_simple_baselines
from .utils import log_step


def train_baselines(prepared: Dict) -> Tuple[List[Dict], Dict[str, Dict], Dict[str, Dict]]:
    """
    Train simple, ARIMA, and deep learning baselines.
    Returns results list, predictions map, and model registry.
    """
    results: List[Dict] = []
    predictions: Dict[str, Dict] = {}
    model_registry: Dict[str, Dict] = {}

    log_step("4", "Training simple baselines (Persistence, Rolling Mean, EMA, Ridge, RF)...")
    simple_results, simple_preds, _ = train_simple_baselines(prepared)
    results.extend(simple_results)
    predictions.update(simple_preds)
    for r in simple_results:
        name = r["Model"]
        model_registry[name] = {
            "model_type": simple_preds[name].get("model_type", "analytical"),
            "predict_fn": simple_preds[name].get("predict_fn"),
            "model": simple_preds[name].get("model"),
            "model_path": simple_preds[name].get("model_path"),
            "result": r,
        }

    log_step("5", "Training ARIMA...")
    arima_result = train_and_evaluate_arima(prepared)
    if arima_result is not None:
        results.append(arima_result)
        predictions["ARIMA"] = {
            "y_true": arima_result["y_true"],
            "y_pred": arima_result["y_pred"],
            "model_type": "arima",
            "model_path": config.MODELS_DIR / "arima_model.joblib",
        }
        model_registry["ARIMA"] = {
            "model_type": "arima",
            "model_path": config.MODELS_DIR / "arima_model.joblib",
            "result": arima_result,
        }

    splits = prepared["splits"]
    input_shape = (prepared["lookback"], prepared["n_features"])

    dl_models = [
        ("6", "LSTM"),
        ("7", "CNN-LSTM"),
        ("8", "Transformer"),
    ]
    for step_num, model_name in dl_models:
        log_step(step_num, f"Training {model_name}...")
        result, registry_entry = _train_dl_baseline(
            model_name=model_name,
            builder=MODEL_BUILDERS[model_name],
            input_shape=input_shape,
            prepared=prepared,
        )
        if result is not None:
            results.append(result)
            predictions[model_name] = {
                "y_true": result["y_true"],
                "y_pred": result["y_pred"],
                "model": registry_entry.get("model"),
                "model_type": "keras",
                "model_path": registry_entry.get("model_path"),
            }
            model_registry[model_name] = registry_entry

    return results, predictions, model_registry


def _train_dl_baseline(
    model_name: str,
    builder,
    input_shape: Tuple[int, int],
    prepared: Dict,
) -> Tuple[Optional[Dict], Dict]:
    splits = prepared["splits"]
    safe_name = model_name.lower().replace("-", "_")
    model_path = config.MODELS_DIR / f"{safe_name}.keras"

    model = compile_model(builder(input_shape))
    model, _, training_time_s = train_keras_model(
        model=model,
        X_train=splits["train"]["X"],
        y_train=splits["train"]["y"],
        X_val=splits["val"]["X"],
        y_val=splits["val"]["y"],
        model_name=model_name,
    )

    result = evaluate_keras_model(
        model=model,
        model_name=model_name,
        X_test=splits["test"]["X"],
        y_test=splits["test"]["y_raw"],
        model_path=model_path,
        training_time_s=training_time_s,
    )
    registry = {
        "model_type": "keras",
        "model": model,
        "model_path": model_path,
        "result": result,
    }
    return result, registry
