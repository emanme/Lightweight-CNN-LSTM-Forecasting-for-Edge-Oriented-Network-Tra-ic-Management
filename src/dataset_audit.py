"""Dataset quality audit and reporting."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from . import metrics
from .utils import log_info, write_text_log


def run_dataset_audit(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    prepared: Optional[Dict] = None,
    rows_removed: int = 0,
    missing_before: int = 0,
    missing_after: int = 0,
) -> Dict:
    """Audit dataset quality and write summary artifacts."""
    throughput_col = config.THROUGHPUT_FEATURE if config.THROUGHPUT_FEATURE in df_clean.columns else target_col
    throughput = pd.to_numeric(df_clean[throughput_col], errors="coerce").fillna(0.0)

    ts_start = ""
    ts_end = ""
    if "timestamp" in df_clean.columns:
        ts = pd.to_datetime(df_clean["timestamp"], errors="coerce")
        if ts.notna().any():
            ts_start = str(ts.min())
            ts_end = str(ts.max())

    train_rows = val_rows = test_rows = 0
    train_seq = val_seq = test_seq = 0
    if prepared is not None:
        n_rows = len(df_clean)
        train_rows = int(n_rows * config.TRAIN_RATIO)
        val_rows = int(n_rows * config.VAL_RATIO)
        test_rows = n_rows - train_rows - val_rows
        train_seq = len(prepared["splits"]["train"]["X"])
        val_seq = len(prepared["splits"]["val"]["X"])
        test_seq = len(prepared["splits"]["test"]["X"])

    near_zero_pct = float(np.mean(throughput < config.NEAR_ZERO_THROUGHPUT_MBPS) * 100.0)

    protocol_summary = {}
    for col in ["tcp_packets", "udp_packets", "icmp_packets", "other_packets"]:
        if col in df_clean.columns:
            protocol_summary[col] = float(df_clean[col].sum())

    small_warning = ""
    if len(df_clean) < config.MIN_ROWS_FOR_DL:
        small_warning = (
            "WARNING: Dataset may be too small for reliable deep learning benchmarking. "
            "Results should be interpreted as preliminary."
        )

    summary = {
        "total_rows": len(df_clean),
        "feature_columns_used": len(feature_cols),
        "target_column": target_col,
        "rows_removed_invalid_target": rows_removed,
        "missing_values_before_fill": missing_before,
        "missing_values_after_fill": missing_after,
        "timestamp_start": ts_start,
        "timestamp_end": ts_end,
        "train_rows": train_rows,
        "validation_rows": val_rows,
        "test_rows": test_rows,
        "train_sequences": train_seq,
        "validation_sequences": val_seq,
        "test_sequences": test_seq,
        "throughput_mean_mbps": round(float(throughput.mean()), 4),
        "throughput_median_mbps": round(float(throughput.median()), 4),
        "throughput_std_mbps": round(float(throughput.std()), 4),
        "throughput_min_mbps": round(float(throughput.min()), 4),
        "throughput_max_mbps": round(float(throughput.max()), 4),
        "near_zero_throughput_pct": round(near_zero_pct, 2),
        "small_dataset_warning": small_warning,
    }

    for key, value in protocol_summary.items():
        summary[key] = value

    _save_selected_features(feature_cols)
    metrics.save_results_table(pd.DataFrame([summary]), config.DATASET_SUMMARY_TABLE)

    report_lines = [
        "Dataset Audit Report",
        "=" * 50,
        f"Total rows: {summary['total_rows']}",
        f"Feature columns used: {summary['feature_columns_used']}",
        f"Target column: {summary['target_column']}",
        f"Rows removed (invalid target): {summary['rows_removed_invalid_target']}",
        f"Missing values before fill: {summary['missing_values_before_fill']}",
        f"Missing values after fill: {summary['missing_values_after_fill']}",
        f"Timestamp start: {summary['timestamp_start']}",
        f"Timestamp end: {summary['timestamp_end']}",
        f"Train rows: {summary['train_rows']}",
        f"Validation rows: {summary['validation_rows']}",
        f"Test rows: {summary['test_rows']}",
        f"Train sequences: {summary['train_sequences']}",
        f"Validation sequences: {summary['validation_sequences']}",
        f"Test sequences: {summary['test_sequences']}",
        f"Throughput mean (Mbps): {summary['throughput_mean_mbps']}",
        f"Throughput median (Mbps): {summary['throughput_median_mbps']}",
        f"Throughput std (Mbps): {summary['throughput_std_mbps']}",
        f"Throughput min (Mbps): {summary['throughput_min_mbps']}",
        f"Throughput max (Mbps): {summary['throughput_max_mbps']}",
        f"Near-zero throughput windows (%): {summary['near_zero_throughput_pct']}",
    ]
    if protocol_summary:
        report_lines.append("Protocol column totals:")
        for key, value in protocol_summary.items():
            report_lines.append(f"  {key}: {value}")
    if small_warning:
        report_lines.append(small_warning)

    write_text_log(config.DATASET_REPORT_LOG, "\n".join(report_lines))
    return summary


def _save_selected_features(feature_cols: List[str]) -> None:
    df = pd.DataFrame({"feature_name": feature_cols, "index": list(range(len(feature_cols)))})
    metrics.save_results_table(df, config.SELECTED_FEATURES_TABLE)


def count_missing_values(df: pd.DataFrame, columns: List[str]) -> int:
    return int(df[columns].isna().sum().sum())
