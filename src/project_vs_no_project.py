"""With-project vs without-project resource allocation simulation."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from . import metrics
from .simple_baselines import rolling_mean_predict, get_throughput_index
from .utils import log_warning, write_text_log


def run_project_simulation(
    proposed_bundle: Optional[Dict],
    predictions_map: Optional[Dict[str, Dict]] = None,
    prepared: Optional[Dict] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Run original and extended allocation simulations."""
    _write_simulation_note()

    if proposed_bundle is None:
        log_warning("Project simulation skipped: proposed predictions unavailable.")
        return [], []

    traffic = np.asarray(proposed_bundle["y_true"], dtype=np.float64)
    predicted = np.asarray(proposed_bundle["y_pred"], dtype=np.float64)

    allocation_without = _rolling_mean_previous(traffic, window=config.ROLLING_WINDOW)
    allocation_with = predicted * config.SIMULATION_SAFETY_FACTOR

    without_metrics = _simulate_scenario(traffic, allocation_without)
    with_metrics = _simulate_scenario(traffic, allocation_with)

    scenario_rows = [
        _format_scenario_row("Without Project", without_metrics),
        _format_scenario_row("With Proposed Model", with_metrics),
    ]
    improvement_rows = _compute_improvements(without_metrics, with_metrics)

    metrics.save_results_table(
        metrics.results_to_dataframe(scenario_rows, table_type="simulation"),
        config.PROJECT_SIM_TABLE,
    )
    metrics.save_results_table(pd.DataFrame(improvement_rows), config.PROJECT_IMPROVEMENT_TABLE)

    if predictions_map is not None and prepared is not None:
        _run_extended_simulation(traffic, predictions_map, prepared)
        _write_forecast_diagnostics(predictions_map)

    return scenario_rows, improvement_rows


def _write_forecast_diagnostics(predictions_map: Dict[str, Dict]) -> None:
    """Export per-model forecast bias and allocation-relevant error metrics."""
    diag_models = ["LSTM", "CNN-LSTM", config.PROPOSED_MODEL_NAME]
    rows = []
    sf = config.SIMULATION_SAFETY_FACTOR

    for model_name in diag_models:
        if model_name not in predictions_map:
            continue
        y_true = np.asarray(predictions_map[model_name]["y_true"], dtype=np.float64)
        y_pred = np.asarray(predictions_map[model_name]["y_pred"], dtype=np.float64)
        bias = y_pred - y_true
        under = y_pred < y_true
        over = y_pred > y_true
        alloc = y_pred * sf
        alloc_error = np.abs(alloc - y_true * sf)

        rows.append(
            {
                "Model": model_name,
                "Mean Bias (Mbps)": round(float(np.mean(bias)), 4),
                "Underpredict %": round(float(np.mean(under) * 100.0), 2),
                "Overpredict %": round(float(np.mean(over) * 100.0), 2),
                "Mean Abs Error (Mbps)": round(float(np.mean(np.abs(bias))), 4),
                "Mean Abs Alloc Error (Mbps)": round(float(np.mean(alloc_error)), 4),
                "Underprovision %": round(
                    float(np.mean(np.maximum(0.0, y_true - alloc) / np.maximum(y_true, 1e-6)) * 100.0),
                    2,
                ),
            }
        )

    if rows:
        metrics.save_results_table(pd.DataFrame(rows), config.FORECAST_DIAGNOSTICS_TABLE)


def _write_simulation_note() -> None:
    note = (
        "NOTE: These results are analytical simulation results based on extracted traffic demand. "
        "They are not live network deployment measurements.\n"
    )
    write_text_log(config.SIMULATION_LOG, note)


def _run_extended_simulation(
    traffic: np.ndarray,
    predictions_map: Dict[str, Dict],
    prepared: Dict,
) -> None:
    throughput_idx = get_throughput_index(prepared["feature_names"])
    X_test = prepared["splits"]["test"]["X"]

    policy_preds = {
        "Reactive Rolling Mean": _rolling_mean_previous(traffic, config.ROLLING_WINDOW),
        "Persistence": np.asarray(
            predictions_map.get("Persistence", {}).get("y_pred", traffic), dtype=np.float64
        ),
    }
    for name in ["LSTM", "CNN-LSTM", config.PROPOSED_MODEL_NAME]:
        if name in predictions_map:
            policy_preds[f"{name} + Safety Factor"] = np.asarray(
                predictions_map[name]["y_pred"], dtype=np.float64
            )

    allocation_rows = []
    sensitivity_rows = []

    policy_list = [
        "Reactive Rolling Mean",
        "Reactive Rolling Mean + Safety Factor",
        "Persistence + Safety Factor",
    ] + [
        f"{n} + Safety Factor" for n in ["LSTM", "CNN-LSTM", config.PROPOSED_MODEL_NAME]
        if f"{n} + Safety Factor" in policy_preds
    ] + ["Oracle Ideal Allocation"]

    policy_preds["Reactive Rolling Mean + Safety Factor"] = policy_preds["Reactive Rolling Mean"]
    policy_preds["Persistence + Safety Factor"] = policy_preds["Persistence"]

    for policy_name in policy_list:
        for sf in config.SAFETY_FACTORS:
            if policy_name == "Oracle Ideal Allocation":
                allocation = traffic * sf
            elif policy_name == "Reactive Rolling Mean":
                allocation = policy_preds["Reactive Rolling Mean"] * sf
            else:
                allocation = policy_preds[policy_name] * sf

            m = _simulate_scenario_extended(traffic, allocation)
            row = {
                "Policy": policy_name,
                "Safety Factor": sf,
                "Avg Latency ms": round(m["avg_latency_ms"], 4),
                "Packet Loss %": round(m["packet_loss_percent"], 4),
                "Jitter ms": round(m["jitter_ms"], 4),
                "Throughput Mbps": round(m["throughput_mbps"], 4),
                "Congestion Score": round(m["congestion_score"], 4),
                "Overprovisioning Ratio": round(m["overprovisioning_ratio"], 4),
                "Underprovisioning Ratio": round(m["underprovisioning_ratio"], 4),
            }
            allocation_rows.append(row)
            sensitivity_rows.append({
                "Policy": policy_name,
                "Safety Factor": sf,
                "Avg Latency ms": row["Avg Latency ms"],
                "Congestion Score": row["Congestion Score"],
            })

    metrics.save_results_table(
        pd.DataFrame(allocation_rows), config.ALLOCATION_POLICY_TABLE
    )
    metrics.save_results_table(
        pd.DataFrame(sensitivity_rows), config.SAFETY_FACTOR_TABLE
    )


def _rolling_mean_previous(series: np.ndarray, window: int) -> np.ndarray:
    allocation = np.zeros_like(series, dtype=np.float64)
    for idx in range(len(series)):
        if idx == 0:
            allocation[idx] = series[idx]
        else:
            start = max(0, idx - window)
            allocation[idx] = np.mean(series[start:idx])
    return np.maximum(allocation, 1e-6)


def _simulate_scenario(traffic: np.ndarray, allocation: np.ndarray) -> Dict[str, float]:
    m = _simulate_scenario_extended(traffic, allocation)
    return {k: v for k, v in m.items() if k in {
        "avg_latency_ms", "packet_loss_percent", "jitter_ms",
        "throughput_mbps", "congestion_score",
    }}


def _simulate_scenario_extended(traffic: np.ndarray, allocation: np.ndarray) -> Dict[str, float]:
    safe_allocation = np.maximum(allocation, 1e-6)
    congestion = np.maximum(0.0, traffic - safe_allocation) / safe_allocation
    latency_ms = 15.0 + congestion * 80.0
    jitter_ms = 2.0 + congestion * 25.0
    packet_loss_percent = congestion * 8.0
    effective_throughput = np.minimum(traffic, safe_allocation) * (1.0 - packet_loss_percent / 100.0)
    overprov = np.maximum(0.0, safe_allocation - traffic) / safe_allocation
    underprov = np.maximum(0.0, traffic - safe_allocation) / np.maximum(traffic, 1e-6)

    return {
        "avg_latency_ms": float(np.mean(latency_ms)),
        "packet_loss_percent": float(np.mean(packet_loss_percent)),
        "jitter_ms": float(np.mean(jitter_ms)),
        "throughput_mbps": float(np.mean(effective_throughput)),
        "congestion_score": float(np.mean(congestion)),
        "overprovisioning_ratio": float(np.mean(overprov)),
        "underprovisioning_ratio": float(np.mean(underprov)),
    }


def _format_scenario_row(scenario: str, values: Dict[str, float]) -> Dict:
    return {
        "Scenario": scenario,
        "Avg Latency ms": metrics.safe_metric(values["avg_latency_ms"]),
        "Packet Loss %": metrics.safe_metric(values["packet_loss_percent"]),
        "Jitter ms": metrics.safe_metric(values["jitter_ms"]),
        "Throughput Mbps": metrics.safe_metric(values["throughput_mbps"]),
        "Congestion Score": metrics.safe_metric(values["congestion_score"]),
    }


def _compute_improvements(without_metrics: Dict, with_metrics: Dict) -> List[Dict]:
    def reduction_pct(before: float, after: float) -> float:
        return round(((before - after) / before) * 100.0, 2) if before else 0.0

    def improvement_pct(before: float, after: float) -> float:
        return round(((after - before) / before) * 100.0, 2) if before else 0.0

    return [
        {"Metric": "Latency reduction %", "Improvement": reduction_pct(
            without_metrics["avg_latency_ms"], with_metrics["avg_latency_ms"])},
        {"Metric": "Packet loss reduction %", "Improvement": reduction_pct(
            without_metrics["packet_loss_percent"], with_metrics["packet_loss_percent"])},
        {"Metric": "Jitter reduction %", "Improvement": reduction_pct(
            without_metrics["jitter_ms"], with_metrics["jitter_ms"])},
        {"Metric": "Throughput improvement %", "Improvement": improvement_pct(
            without_metrics["throughput_mbps"], with_metrics["throughput_mbps"])},
        {"Metric": "Congestion reduction %", "Improvement": reduction_pct(
            without_metrics["congestion_score"], with_metrics["congestion_score"])},
    ]
