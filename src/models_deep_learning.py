"""Deep learning model architectures and training helpers."""

import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from . import config
from . import metrics
from .utils import save_json_log


def build_lstm(input_shape: Tuple[int, int]) -> Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.LSTM(32)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="lstm")


def build_cnn_lstm(input_shape: Tuple[int, int]) -> Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(inputs)
    if input_shape[0] >= 2:
        x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="cnn_lstm")


def _transformer_encoder_block(x, num_heads: int = 2, key_dim: int = 16, ff_dim: int = 32):
    """Lightweight transformer encoder block with residual connections."""
    attn_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim
    )(x, x)
    x = layers.Add()([x, attn_output])
    x = layers.LayerNormalization()(x)

    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(x.shape[-1])(ff)
    x = layers.Add()([x, ff])
    x = layers.LayerNormalization()(x)
    return x


def build_transformer(input_shape: Tuple[int, int]) -> Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.Dense(32)(inputs)
    x = _transformer_encoder_block(x, num_heads=2, key_dim=16, ff_dim=32)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="transformer")


def build_proposed(input_shape: Tuple[int, int]) -> Model:
    """Optimized edge CNN-LSTM forecaster (no Transformer block)."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(
        filters=config.PROPOSED_CONV_FILTERS,
        kernel_size=3,
        activation="relu",
        padding="same",
    )(inputs)
    if config.PROPOSED_USE_BN:
        x = layers.BatchNormalization()(x)
    if config.PROPOSED_USE_MAXPOOL and input_shape[0] >= 2:
        x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.LSTM(config.PROPOSED_LSTM_UNITS, unroll=True)(x)
    x = layers.Dropout(config.PROPOSED_DROPOUT)(x)
    x = layers.Dense(config.PROPOSED_DENSE_UNITS, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="proposed_cnn_lstm")


def build_legacy_hybrid(input_shape: Tuple[int, int]) -> Model:
    """Legacy CNN-LSTM-Transformer hybrid retained for ablation comparison."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.1)(x)

    x = layers.LSTM(32, return_sequences=True)(x)
    x = layers.Dropout(0.1)(x)

    x = _transformer_encoder_block(x, num_heads=2, key_dim=16, ff_dim=32)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="legacy_cnn_lstm_transformer")


def build_without_cnn(input_shape: Tuple[int, int]) -> Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.LSTM(32, return_sequences=True)(inputs)
    x = layers.Dropout(0.1)(x)
    x = _transformer_encoder_block(x, num_heads=2, key_dim=16, ff_dim=32)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="ablation_without_cnn")


def build_without_lstm(input_shape: Tuple[int, int]) -> Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.1)(x)
    x = _transformer_encoder_block(x, num_heads=2, key_dim=16, ff_dim=32)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="ablation_without_lstm")


def build_without_transformer(input_shape: Tuple[int, int]) -> Model:
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(filters=32, kernel_size=3, activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.1)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.1)(x)
    x = layers.Dense(16, activation="relu")(x)
    outputs = layers.Dense(1)(x)
    return Model(inputs, outputs, name="ablation_without_transformer")


MODEL_BUILDERS: Dict[str, Callable[[Tuple[int, int]], Model]] = {
    "LSTM": build_lstm,
    "CNN-LSTM": build_cnn_lstm,
    "Transformer": build_transformer,
    config.PROPOSED_MODEL_NAME: build_proposed,
    "Ablation: Without CNN": build_without_cnn,
    "Ablation: Without LSTM": build_without_lstm,
    "Ablation: Without Transformer": build_without_transformer,
    config.LEGACY_HYBRID_VARIANT: build_legacy_hybrid,
}


def compile_model(model: Model) -> Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="mse",
    )
    return model


def train_keras_model(
    model: Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str,
) -> Tuple[Model, Dict, float]:
    """Train a Keras model with early stopping and checkpointing."""
    from .utils import log_info

    log_info(f"Training {model_name} model...")
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_start = time.perf_counter()
    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace(":", "")
        .replace("-", "_")
    )
    model_path = config.MODELS_DIR / f"{safe_name}.keras"

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    save_json_log(
        history.history,
        config.LOGS_DIR / f"{safe_name}_history.json",
    )

    if model_path.exists():
        model = tf.keras.models.load_model(model_path)

    training_time_s = metrics.measure_training_time_s(train_start, time.perf_counter())
    log_info(f"{model_name} training completed.")
    return model, history.history, training_time_s


def evaluate_keras_model(
    model: Model,
    model_name: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_path: Path,
    training_time_s: float = 0.0,
) -> Dict:
    """Evaluate a trained Keras model and return a metrics row."""
    y_pred = model.predict(X_test, verbose=0).reshape(-1)
    inference_stats = metrics.measure_keras_inference_time_ms(model, X_test)

    result = metrics.build_result_row(
        model_name=model_name,
        y_true=y_test,
        y_pred=y_pred,
        inference_time_ms=inference_stats,
        model_size_mb=metrics.get_model_size_mb(model_path),
        parameters=metrics.count_parameters(model),
        training_time_s=training_time_s,
        model_path=model_path,
    )
    return result
