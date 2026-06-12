"""Publication-ready matplotlib charts."""

import csv
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .utils import log_warning

ANALYTICAL_MODELS = {"Persistence", "Rolling Mean", "EMA"}
SERIALIZED_SIZE_MODELS = {
    "Ridge Regression",
    "Random Forest",
    "ARIMA",
    "LSTM",
    "CNN-LSTM",
    "Transformer",
    config.PROPOSED_MODEL_NAME,
}
KEY_INFERENCE_LABELS = {
    "Ridge Regression",
    "Random Forest",
    "LSTM",
    "CNN-LSTM",
    "Transformer",
    config.PROPOSED_MODEL_NAME,
}
_LEADER_LINE_MODELS = {"LSTM", "CNN-LSTM", "Transformer", config.PROPOSED_MODEL_NAME}
# Per-model label offsets: (dx, dy) in points, ha, va
_SCATTER_LABEL_OFFSETS: Dict[str, tuple] = {
    "LSTM": (-2, 12, "right", "bottom"),
    "CNN-LSTM": (6, -10, "left", "top"),
    config.PROPOSED_MODEL_NAME: (6, 10, "left", "bottom"),
    "Transformer": (6, 4, "left", "center"),
    "Ridge Regression": (6, 0, "left", "center"),
    "Random Forest": (6, 0, "left", "center"),
    "ARIMA": (6, 0, "left", "center"),
}
DEEP_MODELS = {"LSTM", "CNN-LSTM", "Transformer", config.PROPOSED_MODEL_NAME}
CATASTROPHIC_POLICIES = {"Persistence + Safety Factor"}
NORMAL_POLICIES = {
    "Reactive Rolling Mean",
    "LSTM + Safety Factor",
    "CNN-LSTM + Safety Factor",
    f"{config.PROPOSED_MODEL_NAME} + Safety Factor",
    "Oracle Ideal Allocation",
}
LEARNING_POLICIES = {
    "LSTM + Safety Factor",
    "CNN-LSTM + Safety Factor",
    f"{config.PROPOSED_MODEL_NAME} + Safety Factor",
    "Oracle Ideal Allocation",
}
SIM_SCENARIO_LABELS = {
    "Without Project": "Without Project",
    "With Proposed Model": "With Proposed",
}


def generate_all_charts(
    forecasting_results: List[Dict],
    ablation_results: List[Dict],
    proposed_bundle: Optional[Dict],
    simulation_results: List[Dict],
    predictions_map: Optional[Dict[str, Dict]] = None,
) -> None:
    """Generate all required research charts."""
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    if proposed_bundle is not None:
        _plot_actual_vs_predicted(proposed_bundle)

    if forecasting_results:
        _plot_metric_comparison(
            forecasting_results, "RMSE", "Model RMSE Comparison", "model_rmse_comparison.png"
        )
        _plot_metric_comparison(
            forecasting_results, "MAE", "Model MAE Comparison", "model_mae_comparison.png"
        )
        _plot_accuracy_vs_size(forecasting_results)
        _plot_accuracy_vs_inference(forecasting_results)

    _plot_inference_from_edge_table()
    _plot_model_size_charts()

    if predictions_map:
        _plot_error_distribution(predictions_map)

    if ablation_results:
        _plot_ablation_rmse(ablation_results)

    _plot_simulation_charts()
    _plot_lookback_if_available()
    _plot_allocation_policy_if_available()
    _plot_safety_factor_if_available()
    _sync_charts_to_paper()


def _coerce_float(value) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _annotate_scatter_label(ax, x: float, y: float, label: str, model: str) -> None:
    """Place scatter labels with per-model offsets to avoid overlap in tight clusters."""
    dx, dy, ha, va = _SCATTER_LABEL_OFFSETS.get(model, (6, 0, "left", "center"))
    kw: Dict = {
        "xytext": (dx, dy),
        "textcoords": "offset points",
        "fontsize": 9,
        "ha": ha,
        "va": va,
        "alpha": 0.9,
    }
    if model in _LEADER_LINE_MODELS:
        kw["arrowprops"] = dict(arrowstyle="-", color="0.4", lw=0.6, shrinkA=2, shrinkB=2)
    ax.annotate(label, (x, y), **kw)


def _format_bar_label(height: float, kind: str = "default", model: str = "") -> str:
    if np.isnan(height):
        return ""
    if kind == "inference":
        if model in ANALYTICAL_MODELS:
            return "N/A"
        if height == 0.0:
            return "N/A"
        if 0.0 < height < 0.001:
            return "<0.001"
        return f"{height:.4f}"
    if kind == "simulation":
        return f"{height:.2f}"
    if kind == "rmse":
        return f"{height:.3f}"
    return f"{height:.3f}"


def _sync_charts_to_paper() -> None:
    dest_dir = config.PROJECT_ROOT / "paper" / "figures"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in config.CHARTS_DIR.glob("*.png"):
        shutil.copy2(src, dest_dir / src.name)
    print(f"  Synced charts to {dest_dir}")


def _plot_actual_vs_predicted(proposed_bundle: Dict) -> None:
    y_true = np.asarray(proposed_bundle["y_true"])
    y_pred = np.asarray(proposed_bundle["y_pred"])
    max_points = 500
    if len(y_true) > max_points:
        y_true, y_pred = y_true[:max_points], y_pred[:max_points]
    plt.figure(figsize=(10, 5))
    plt.plot(y_true, label="Actual Throughput", linewidth=1.5)
    plt.plot(y_pred, label="Proposed Prediction", linewidth=1.5)
    plt.title("Actual vs Predicted Throughput (Proposed Model)")
    plt.xlabel("Test Sample Index")
    plt.ylabel("Throughput (Mbps)")
    plt.legend()
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "actual_vs_predicted_proposed.png")


def _plot_metric_comparison(results, metric_key, title, filename, ylabel=None):
    labels = [row["Model"] for row in results if metric_key in row]
    values = [_coerce_float(row[metric_key]) for row in results if metric_key in row]
    plt.figure(figsize=(12, 5))
    bars = plt.bar(labels, values, color="#4C78A8")
    plt.title(title)
    plt.ylabel(ylabel or metric_key)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    _annotate_bars(bars, kind="rmse")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / filename)


def _plot_ablation_rmse(ablation_results):
    labels = [row.get("Variant", row.get("Model", "")) for row in ablation_results]
    values = [_coerce_float(row["RMSE"]) for row in ablation_results]
    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, values, color="#F58518", width=0.35)
    plt.title("Ablation Study RMSE Comparison")
    plt.ylabel("RMSE")
    plt.xticks(rotation=20, ha="right")
    _annotate_bars(bars, kind="rmse")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "ablation_rmse_comparison.png")


def _load_simulation_rows() -> List[Dict]:
    path = config.PROJECT_SIM_TABLE
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8")))


def _plot_simulation_charts() -> None:
    rows = _load_simulation_rows()
    if not rows:
        log_warning("Simulation charts skipped: project_vs_no_project_results.csv not found.")
        return
    _plot_simulation_metric(
        rows, "Avg Latency ms",
        "Project vs No Project: Average Latency",
        "project_vs_no_project_latency.png", "Average Latency (ms)",
    )
    _plot_simulation_metric(
        rows, "Packet Loss %",
        "Project vs No Project: Packet Loss",
        "project_vs_no_project_packet_loss.png", "Packet Loss (%)",
    )


def _plot_simulation_metric(simulation_results, metric_key, title, filename, ylabel):
    labels = []
    values = []
    for row in simulation_results:
        scenario = row.get("Scenario", "")
        labels.append(SIM_SCENARIO_LABELS.get(scenario, scenario))
        values.append(_coerce_float(row.get(metric_key)))
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color="#54A24B", width=0.25)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=10, ha="right")
    _annotate_bars(bars, kind="simulation")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / filename)


def _plot_inference_from_edge_table() -> None:
    path = config.EDGE_EFFICIENCY_TABLE
    if not path.exists():
        log_warning("inference_time_comparison.png skipped: edge_efficiency_results.csv not found.")
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    filtered = [r for r in rows if "TFLite" not in r.get("Model Version", "")]
    labels = [r["Model"] for r in filtered]
    values = [_coerce_float(r["Inference Time Mean (ms)"]) for r in filtered]
    plt.figure(figsize=(12, 5))
    bars = plt.bar(labels, values, color="#4C78A8")
    plt.title("Inference Time Comparison")
    plt.ylabel("Inference Time (ms)")
    plt.xticks(rotation=30, ha="right")
    _annotate_bars(bars, kind="inference", labels=labels)
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "inference_time_comparison.png")


def _plot_model_size_charts() -> None:
    path = config.EDGE_EFFICIENCY_TABLE
    if not path.exists():
        log_warning("model size charts skipped: edge_efficiency_results.csv not found.")
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    filtered = [r for r in rows if "TFLite" not in r.get("Model Version", "")]
    naive = ANALYTICAL_MODELS
    deployable = [r for r in filtered if r["Model"] not in naive]

    labels_all = [r["Model"] for r in deployable]
    values_all = [_coerce_float(r["Model Size (MB)"]) for r in deployable]
    plt.figure(figsize=(12, 5))
    bars = plt.bar(labels_all, values_all, color="#4C78A8")
    plt.title("Model Size Comparison (All Models, Log Scale)")
    plt.ylabel("Model Size (MB, log scale)")
    plt.yscale("log")
    plt.xticks(rotation=30, ha="right")
    _annotate_bars(bars, kind="rmse")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "model_size_comparison_log.png")

    deep_rows = [r for r in deployable if r["Model"] in DEEP_MODELS]
    labels_deep = [r["Model"] for r in deep_rows]
    values_deep = [_coerce_float(r["Model Size (MB)"]) for r in deep_rows]
    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels_deep, values_deep, color="#4C78A8", width=0.5)
    plt.title("Model Size Comparison (Deep Models)")
    plt.ylabel("Model Size (MB)")
    plt.xticks(rotation=20, ha="right")
    _annotate_bars(bars, kind="rmse")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "model_size_comparison_deep.png")

    # Legacy filename kept for any external references
    shutil.copy2(
        config.CHARTS_DIR / "model_size_comparison_log.png",
        config.CHARTS_DIR / "model_size_comparison.png",
    )


def _plot_error_distribution(predictions_map: Dict[str, Dict]) -> None:
    data = []
    labels = []
    for name, bundle in predictions_map.items():
        if "y_true" not in bundle or "y_pred" not in bundle:
            continue
        errors = np.abs(np.asarray(bundle["y_true"]) - np.asarray(bundle["y_pred"]))
        if len(errors) > 2000:
            errors = errors[:2000]
        data.append(errors)
        labels.append(name)
    if not data:
        return
    plt.figure(figsize=(12, 6))
    plt.boxplot(data, labels=labels)
    plt.title("Absolute Error Distribution by Model")
    plt.ylabel("Absolute Error (Mbps)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "error_distribution_by_model.png")


def _plot_accuracy_vs_size(forecasting_results: List[Dict]) -> None:
    points = []
    for r in forecasting_results:
        model = r.get("Model")
        if model not in SERIALIZED_SIZE_MODELS:
            continue
        size = _coerce_float(r.get("Model Size (MB)", 0))
        if size <= 0:
            continue
        points.append((size, _coerce_float(r.get("RMSE")), model))
    if not points:
        return
    sizes, rmses, names = zip(*points)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(sizes, rmses, s=60, alpha=0.8)
    for x, y, name in zip(sizes, rmses, names):
        label = "Proposed" if name == config.PROPOSED_MODEL_NAME else name
        _annotate_scatter_label(ax, x, y, label, name)
    ax.set_xscale("log")
    ax.set_xlabel("Model size (MB, log scale)")
    ax.set_ylabel("RMSE")
    ax.set_title("Accuracy vs Model Size")
    fig.subplots_adjust(right=0.95)
    fig.tight_layout()
    _save_chart(config.CHARTS_DIR / "accuracy_vs_model_size.png")


def _plot_accuracy_vs_inference(forecasting_results: List[Dict]) -> None:
    x_floor = 1e-4
    times = []
    rmses = []
    names = []
    for r in forecasting_results:
        t = _coerce_float(r.get("Inference Time (ms)", 0))
        times.append(max(t, x_floor))
        rmses.append(_coerce_float(r.get("RMSE")))
        names.append(r.get("Model"))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(times, rmses, s=60, alpha=0.8, color="#E45756")
    for x, y, name in zip(times, rmses, names):
        if name in KEY_INFERENCE_LABELS:
            label = "Proposed" if name == config.PROPOSED_MODEL_NAME else name
            _annotate_scatter_label(ax, x, y, label, name)
    ax.set_xscale("log")
    ax.set_xlabel("Inference time (ms, log scale)")
    ax.set_ylabel("RMSE")
    ax.set_title("Accuracy vs Inference Time")
    fig.subplots_adjust(right=0.95)
    fig.tight_layout()
    _save_chart(config.CHARTS_DIR / "accuracy_vs_inference_time.png")


def _plot_lookback_if_available() -> None:
    path = config.LOOKBACK_SENSITIVITY_TABLE
    if not path.exists():
        log_warning("lookback_rmse_comparison.png skipped: lookback results not found.")
        return
    df = pd.read_csv(path)
    if df.empty:
        return
    plot_models = ["LSTM", "CNN-LSTM", config.PROPOSED_MODEL_NAME]
    df = df[df["Model"].isin(plot_models)]
    if df.empty:
        return
    plt.figure(figsize=(10, 6))
    for model in plot_models:
        sub = df[df["Model"] == model]
        if sub.empty:
            continue
        plt.plot(sub["Lookback"], sub["RMSE"], marker="o", label=model)
    plt.xlabel("Lookback")
    plt.ylabel("RMSE")
    plt.title("Lookback Sensitivity: RMSE by Model")
    plt.legend(fontsize=7)
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "lookback_rmse_comparison.png")


def _plot_allocation_policy_if_available() -> None:
    path = config.ALLOCATION_POLICY_TABLE
    if not path.exists():
        log_warning("allocation policy charts skipped: table not found.")
        return
    df = pd.read_csv(path)
    sf = config.SIMULATION_SAFETY_FACTOR
    sub = df[df["Safety Factor"] == sf]
    if sub.empty:
        sub = df.groupby("Policy").first().reset_index()

    normal = sub[sub["Policy"].isin(NORMAL_POLICIES)].copy()
    if normal.empty:
        normal = sub[~sub["Policy"].isin(CATASTROPHIC_POLICIES)]

    plt.figure(figsize=(12, 5))
    latencies = [_coerce_float(v) for v in normal["Avg Latency ms"]]
    bars = plt.bar(normal["Policy"], latencies, color="#72B7B2", width=0.5)
    plt.title(f"Allocation Policy Latency Comparison (SF={sf})")
    plt.ylabel("Average Latency (ms)")
    plt.xticks(rotation=30, ha="right")
    _annotate_bars(bars, kind="simulation")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "allocation_policy_latency_comparison.png")

    plt.figure(figsize=(12, 5))
    all_lat = [_coerce_float(v) for v in sub["Avg Latency ms"]]
    bars = plt.bar(sub["Policy"], all_lat, color="#72B7B2", width=0.5)
    plt.title(f"Allocation Policy Latency Comparison (SF={sf}, Log Scale)")
    plt.ylabel("Average Latency (ms, log scale)")
    plt.yscale("log")
    plt.xticks(rotation=30, ha="right")
    _annotate_bars(bars, kind="simulation")
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "allocation_policy_latency_comparison_log.png")


def _plot_safety_factor_if_available() -> None:
    path = config.SAFETY_FACTOR_TABLE
    if not path.exists():
        log_warning("safety factor charts skipped: table not found.")
        return
    df = pd.read_csv(path)

    plt.figure(figsize=(10, 6))
    for policy in sorted(LEARNING_POLICIES):
        sub = df[df["Policy"] == policy]
        if sub.empty:
            continue
        plt.plot(
            sub["Safety Factor"], sub["Congestion Score"],
            marker="o", label=policy,
        )
    plt.xlabel("Safety Factor")
    plt.ylabel("Congestion Score")
    plt.title("Safety Factor Trade-off (Learning-Based Policies)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "safety_factor_tradeoff.png")

    plt.figure(figsize=(10, 6))
    for policy in df["Policy"].unique():
        sub = df[df["Policy"] == policy]
        plt.plot(
            sub["Safety Factor"], sub["Congestion Score"],
            marker="o", label=policy,
        )
    plt.xlabel("Safety Factor")
    plt.ylabel("Congestion Score (log scale)")
    plt.yscale("log")
    plt.title("Safety Factor Trade-off (All Policies, Log Scale)")
    plt.legend(fontsize=6)
    plt.tight_layout()
    _save_chart(config.CHARTS_DIR / "safety_factor_tradeoff_all_log.png")


def _annotate_bars(bars, kind: str = "default", labels: Optional[List[str]] = None) -> None:
    for idx, bar in enumerate(bars):
        height = bar.get_height()
        if np.isnan(height):
            continue
        model = labels[idx] if labels and idx < len(labels) else ""
        label = _format_bar_label(height, kind=kind, model=model)
        if not label:
            continue
        plt.text(
            bar.get_x() + bar.get_width() / 2.0, height,
            label, ha="center", va="bottom", fontsize=9,
        )


def _save_chart(path: Path) -> None:
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved chart: {path}")
