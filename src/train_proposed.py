"""Train and evaluate the proposed CNN-LSTM model."""

from typing import Dict, Optional, Tuple

from . import config
from .models_deep_learning import (
    MODEL_BUILDERS,
    compile_model,
    evaluate_keras_model,
    train_keras_model,
)


def train_proposed(prepared: Dict) -> Tuple[Optional[Dict], Optional[Dict], Dict]:
    """Train the proposed optimized CNN-LSTM model."""
    model_name = config.PROPOSED_MODEL_NAME
    input_shape = (prepared["lookback"], prepared["n_features"])
    model_path = config.MODELS_DIR / "proposed_cnn_lstm.keras"

    model = compile_model(MODEL_BUILDERS[model_name](input_shape))
    model, _, training_time_s = train_keras_model(
        model=model,
        X_train=prepared["splits"]["train"]["X"],
        y_train=prepared["splits"]["train"]["y"],
        X_val=prepared["splits"]["val"]["X"],
        y_val=prepared["splits"]["val"]["y"],
        model_name=model_name,
    )

    result = evaluate_keras_model(
        model=model,
        model_name=model_name,
        X_test=prepared["splits"]["test"]["X"],
        y_test=prepared["splits"]["test"]["y_raw"],
        model_path=model_path,
        training_time_s=training_time_s,
    )

    prediction_bundle = {
        "model": model,
        "model_path": model_path,
        "y_true": result["y_true"],
        "y_pred": result["y_pred"],
        "model_type": "keras",
    }
    registry = {
        "model_type": "keras",
        "model": model,
        "model_path": model_path,
        "result": result,
    }
    return result, prediction_bundle, registry
