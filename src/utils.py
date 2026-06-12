"""Utility helpers for logging, reproducibility, and safe execution."""

import json
import random
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import config


def set_seeds(seed: int = config.SEED) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def ensure_dirs() -> None:
    """Create all required output directories."""
    for directory in [
        config.TABLES_DIR,
        config.CHARTS_DIR,
        config.MODELS_DIR,
        config.LOGS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def log_step(step: str, message: str) -> None:
    """Print a formatted pipeline step message."""
    print(f"[STEP {step}] {message}", flush=True)


def log_info(message: str) -> None:
    """Print an informational message."""
    print(f"[INFO] {message}", flush=True)


def log_warning(message: str) -> None:
    """Print a clear warning message."""
    print(f"WARNING: {message}", flush=True)


def log_done(message: str = "All available results saved in the results folder.") -> None:
    """Print completion message."""
    print(f"[DONE] {message}", flush=True)


def save_json_log(data: Any, path: Path) -> None:
    """Save a JSON-serializable object to the logs directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=_json_default)


def write_text_log(path: Path, content: str) -> None:
    """Write plain text to a log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    log_info(f"Saved log: {path}")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def safe_run(
    func: Callable[..., Any],
    description: str,
    default: Any = None,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run a function and continue the pipeline on failure."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        log_warning(f"{description} failed: {exc}")
        return default


def bootstrap_dataset() -> bool:
    """Ensure the dataset exists in the project data folder."""
    if config.DATA_PATH.exists():
        return True

    for fallback in config.REPO_DATA_FALLBACKS:
        if fallback.exists():
            config.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fallback, config.DATA_PATH)
            log_info(f"Copied dataset from {fallback} to {config.DATA_PATH}")
            return True

    print(
        "ERROR: data/traffic_timeseries.csv not found. "
        "Please copy your generated traffic_timeseries.csv into the data folder."
    )
    return False


def suppress_noisy_warnings() -> None:
    """Reduce noisy third-party warnings during training."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


def append_text_log(path: Path, content: str) -> None:
    """Append text to a log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(content)
