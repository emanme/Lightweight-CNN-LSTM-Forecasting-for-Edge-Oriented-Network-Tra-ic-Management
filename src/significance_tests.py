"""Statistical significance tests on forecasting errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config
from . import metrics
from .utils import log_info, log_step

RMSE_DIFF_NOTE = (
    "rmse_diff = proposed_rmse - cnn_lstm_rmse; positive => CNN-LSTM better"
)


def _prediction_path(model_name: str, seed: int) -> Path:
    train_name = f"{model_name} (seed={seed})"
    safe = train_name.lower().replace(" ", "_").replace(":", "").replace("-", "_")
    return config.LOGS_DIR / "seed_predictions" / f"{safe}.json"


def _wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    try:
        from scipy.stats import wilcoxon

        stat, p_value = wilcoxon(x, y, alternative="two-sided")
        return float(stat), float(p_value)
    except ImportError:
        diff = x - y
        abs_diff = np.abs(diff)
        ranks = pd.Series(abs_diff).rank(method="average").values
        signed_ranks = np.where(diff > 0, ranks, np.where(diff < 0, -ranks, 0))
        w_plus = signed_ranks[signed_ranks > 0].sum()
        w_minus = -signed_ranks[signed_ranks < 0].sum()
        return float(min(w_plus, w_minus)), float("nan")


def _diebold_mariano(e_cnn: np.ndarray, e_proposed: np.ndarray) -> Tuple[float, float]:
    """DM on squared errors: e_cnn and e_proposed are forecast errors."""
    d = e_cnn**2 - e_proposed**2
    d_bar = np.mean(d)
    n = len(d)
    gamma0 = np.var(d, ddof=1)
    dm_stat = d_bar / np.sqrt(gamma0 / n) if gamma0 > 0 else 0.0
    try:
        from scipy.stats import norm

        p_value = 2.0 * (1.0 - norm.cdf(abs(dm_stat)))
    except ImportError:
        p_value = float("nan")
    return float(dm_stat), float(p_value)


def _bootstrap_rmse_diff_ci(
    y_true: np.ndarray,
    y_pred_cnn: np.ndarray,
    y_pred_proposed: np.ndarray,
    n_boot: int = 2000,
) -> Tuple[float, float, float]:
    """Bootstrap CI for rmse_diff = proposed_rmse - cnn_lstm_rmse."""
    rng = np.random.default_rng(config.SEED)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rmse_cnn = np.sqrt(np.mean((y_true[idx] - y_pred_cnn[idx]) ** 2))
        rmse_proposed = np.sqrt(np.mean((y_true[idx] - y_pred_proposed[idx]) ** 2))
        diffs.append(rmse_proposed - rmse_cnn)
    diffs = np.asarray(diffs)
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def _favored_model(lower_is_better_a: float, lower_is_better_b: float, label_a: str, label_b: str) -> str:
    if lower_is_better_a < lower_is_better_b:
        return f"Favors: {label_a}"
    if lower_is_better_b < lower_is_better_a:
        return f"Favors: {label_b}"
    return "No clear direction"


def run_significance_tests() -> List[Dict]:
    """Compare CNN-LSTM vs Proposed CNN-LSTM using seed-averaged predictions."""
    log_step("SIG", "Running significance tests...")
    model_cnn = "CNN-LSTM"
    model_proposed = config.PROPOSED_MODEL_NAME

    y_true = None
    preds_cnn: List[np.ndarray] = []
    preds_proposed: List[np.ndarray] = []

    for seed in config.STABILITY_SEEDS:
        path_cnn = _prediction_path(model_cnn, seed)
        path_proposed = _prediction_path(model_proposed, seed)
        if not path_cnn.exists() or not path_proposed.exists():
            continue
        payload_cnn = json.loads(path_cnn.read_text(encoding="utf-8"))
        payload_proposed = json.loads(path_proposed.read_text(encoding="utf-8"))
        yt = np.asarray(payload_cnn["y_true"], dtype=np.float64)
        if y_true is None:
            y_true = yt
        preds_cnn.append(np.asarray(payload_cnn["y_pred"], dtype=np.float64))
        preds_proposed.append(np.asarray(payload_proposed["y_pred"], dtype=np.float64))

    if not preds_cnn or not preds_proposed or y_true is None:
        log_info("Significance tests skipped: seed predictions missing.")
        return []

    y_pred_cnn = np.mean(preds_cnn, axis=0)
    y_pred_proposed = np.mean(preds_proposed, axis=0)
    abs_cnn = np.abs(y_true - y_pred_cnn)
    abs_proposed = np.abs(y_true - y_pred_proposed)
    err_cnn = y_true - y_pred_cnn
    err_proposed = y_true - y_pred_proposed

    w_stat, w_p = _wilcoxon_signed_rank(abs_cnn, abs_proposed)
    dm_stat, dm_p = _diebold_mariano(err_cnn, err_proposed)
    mean_diff, ci_lo, ci_hi = _bootstrap_rmse_diff_ci(y_true, y_pred_cnn, y_pred_proposed)

    wilcoxon_dir = _favored_model(
        float(np.median(abs_cnn)),
        float(np.median(abs_proposed)),
        model_cnn,
        model_proposed,
    )
    dm_dir = (
        f"Favors: {model_cnn}" if dm_stat > 0 else f"Favors: {model_proposed}"
        if dm_stat < 0
        else "No clear direction"
    )
    # negative rmse_diff => proposed lower RMSE => favors proposed (see RMSE_DIFF_NOTE)
    bootstrap_dir = (
        f"Favors: {model_proposed}" if mean_diff < 0 else f"Favors: {model_cnn}"
        if mean_diff > 0
        else "No clear direction"
    )

    rows = [
        {
            "Test": "RMSE diff convention",
            "Statistic": "N/A",
            "p-value": "N/A",
            "Notes": RMSE_DIFF_NOTE,
        },
        {
            "Test": "Wilcoxon signed-rank (|error|)",
            "Statistic": round(w_stat, 4),
            "p-value": round(w_p, 4) if not np.isnan(w_p) else "N/A",
            "Notes": f"H0: median |error| equal; {wilcoxon_dir}",
        },
        {
            "Test": "Diebold-Mariano (squared error)",
            "Statistic": round(dm_stat, 4),
            "p-value": round(dm_p, 4) if not np.isnan(dm_p) else "N/A",
            "Notes": f"H0: equal forecast accuracy; {dm_dir}",
        },
        {
            "Test": "Bootstrap RMSE difference 95% CI",
            "Statistic": round(mean_diff, 4),
            "p-value": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            "Notes": f"{RMSE_DIFF_NOTE}; {bootstrap_dir}",
        },
    ]
    metrics.save_results_table(pd.DataFrame(rows), config.SIGNIFICANCE_TABLE)
    return rows
