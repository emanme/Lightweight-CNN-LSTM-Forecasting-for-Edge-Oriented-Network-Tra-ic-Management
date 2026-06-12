"""Dataset duration audit from timestamp fields and PCAP filenames."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from . import metrics
from .utils import log_info, log_step, write_text_log


def _count_pcaps() -> int:
    pcap_dir = config.PROJECT_ROOT / "data" / "raw_pcaps"
    if not pcap_dir.exists():
        return 0
    return len(list(pcap_dir.glob("*.pcap*")))


def _day_row_stats(ts: pd.Series) -> Tuple[int, float, int, int, str]:
    dates = ts.dt.date
    unique_dates = sorted(dates.unique())
    counts = dates.value_counts().sort_index()
    rows_per_day_mean = float(counts.mean()) if len(counts) else 0.0
    rows_per_day_min = int(counts.min()) if len(counts) else 0
    rows_per_day_max = int(counts.max()) if len(counts) else 0
    dates_covered = ";".join(str(d) for d in unique_dates)
    return len(unique_dates), rows_per_day_mean, rows_per_day_min, rows_per_day_max, dates_covered


def _missing_date_gaps(unique_dates: List) -> str:
    if len(unique_dates) < 2:
        return "none"
    gaps = []
    for prev, curr in zip(unique_dates, unique_dates[1:]):
        delta = (curr - prev).days
        if delta > 1:
            gaps.append(f"{prev}->{curr} ({delta - 1} missing day(s))")
    return "; ".join(gaps) if gaps else "none"


def _detect_repeated_day_pattern(df: pd.DataFrame, ts: pd.Series, path: Path) -> bool:
    if df.empty:
        return False
    if path == config.SYNTHETIC_30D_PATH or "synthetic" in path.name.lower():
        meta_path = config.SYNTHETIC_30D_METADATA_PATH
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("is_synthetic"):
                    return True
            except (json.JSONDecodeError, OSError):
                pass
    dates = ts.dt.date
    day_counts = dates.value_counts()
    if day_counts.empty:
        return False
    unique_counts = day_counts.unique()
    if len(unique_counts) == 1 and len(day_counts) > 3:
        return True
    span_days = (dates.max() - dates.min()).days + 1
    unique_days = dates.nunique()
    if span_days >= 10 and unique_days <= 5 and len(df) > unique_days * 1000:
        return True
    if path == config.SYNTHETIC_30D_PATH and span_days >= 10 and unique_days >= 10:
        return True
    return False


def _audit_file(path: Path, dataset_name: str, classification: str) -> Dict:
    if not path.exists():
        return {
            "dataset_name": dataset_name,
            "file_path": str(path),
            "first_timestamp": "",
            "last_timestamp": "",
            "unique_calendar_days": 0,
            "dates_covered": "",
            "rows_per_day_mean": 0,
            "rows_per_day_min": 0,
            "rows_per_day_max": 0,
            "total_rows": 0,
            "missing_dates_gaps": "file not found",
            "classification": classification,
            "repeated_day_pattern_detected": False,
            "pcap_files_found": _count_pcaps(),
            "notes": "missing",
        }

    df = pd.read_csv(path)
    total_rows = len(df)
    pcap_count = _count_pcaps()

    if "timestamp" not in df.columns:
        return {
            "dataset_name": dataset_name,
            "file_path": str(path),
            "first_timestamp": "",
            "last_timestamp": "",
            "unique_calendar_days": 0,
            "dates_covered": "",
            "rows_per_day_mean": 0,
            "rows_per_day_min": 0,
            "rows_per_day_max": 0,
            "total_rows": total_rows,
            "missing_dates_gaps": "no timestamp column",
            "classification": classification,
            "repeated_day_pattern_detected": False,
            "pcap_files_found": pcap_count,
            "notes": "no timestamp column",
        }

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    valid = ts.notna()
    ts = ts[valid]
    unique_days, rpm_mean, rpm_min, rpm_max, dates_covered = _day_row_stats(ts)
    unique_date_list = sorted(ts.dt.date.unique())
    gaps = _missing_date_gaps(unique_date_list)
    repeated = _detect_repeated_day_pattern(df, ts, path)

    if classification == "real_capture" and repeated:
        classification = "real_capture"
    elif repeated and "synthetic" in dataset_name.lower():
        classification = "synthetic_extension"

    notes = "real captured traffic" if classification == "real_capture" else "synthetic or repeated extension"
    if repeated and classification != "real_capture":
        notes = "cyclically repeated real days detected; not independent field capture"

    return {
        "dataset_name": dataset_name,
        "file_path": str(path),
        "first_timestamp": str(ts.min()) if len(ts) else "",
        "last_timestamp": str(ts.max()) if len(ts) else "",
        "unique_calendar_days": unique_days,
        "dates_covered": dates_covered,
        "rows_per_day_mean": round(rpm_mean, 2),
        "rows_per_day_min": rpm_min,
        "rows_per_day_max": rpm_max,
        "total_rows": total_rows,
        "missing_dates_gaps": gaps,
        "classification": classification,
        "repeated_day_pattern_detected": repeated,
        "pcap_files_found": pcap_count,
        "notes": notes,
    }


def _prepare_clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror data_loader target cleaning so split counts match dataset_summary.csv."""
    clean = df.copy()
    if "timestamp" in clean.columns:
        clean["timestamp"] = pd.to_datetime(clean["timestamp"], errors="coerce")
        clean = clean.sort_values("timestamp").reset_index(drop=True)

    target_col = config.PRIMARY_TARGET
    if target_col not in clean.columns and config.THROUGHPUT_FEATURE in clean.columns:
        target_col = config.THROUGHPUT_FEATURE

    if target_col in clean.columns:
        clean[target_col] = pd.to_numeric(clean[target_col], errors="coerce")
        clean = clean.replace([np.inf, -np.inf], np.nan)
        clean = clean.dropna(subset=[target_col]).reset_index(drop=True)

    return clean


def _split_temporal_rows(df: pd.DataFrame) -> List[Dict]:
    if "timestamp" not in df.columns or df.empty:
        return []

    df = _prepare_clean_df(df)
    n_rows = len(df)
    train_end = int(n_rows * config.TRAIN_RATIO)
    val_end = train_end + int(n_rows * config.VAL_RATIO)
    ts = pd.to_datetime(df["timestamp"], errors="coerce")

    splits = [
        ("Train", 0, train_end, "model training"),
        ("Validation", train_end, val_end, "early stopping / tuning"),
        ("Test", val_end, n_rows, "final evaluation"),
    ]
    rows: List[Dict] = []
    for name, start, end, purpose in splits:
        seg = ts.iloc[start:end]
        seq_count = max(0, (end - start) - config.LOOKBACK - config.HORIZON + 1)
        rows.append(
            {
                "Split": name,
                "Date range": f"{seg.min().date()} -- {seg.max().date()}" if len(seg) else "",
                "Rows": end - start,
                "Sequences": seq_count,
                "Purpose": purpose,
            }
        )
    return rows


def run_dataset_duration_audit() -> Tuple[List[Dict], List[Dict]]:
    """Audit primary and synthetic dataset durations; write CSV and report."""
    log_step("AUDIT", "Running dataset duration audit...")
    pcap_count = _count_pcaps()

    audits = [
        _audit_file(config.DATA_PATH, "primary", "real_capture"),
    ]
    if config.SYNTHETIC_30D_PATH.exists():
        audits.append(
            _audit_file(
                config.SYNTHETIC_30D_PATH,
                "synthetic_30d_extension",
                "synthetic_extension",
            )
        )

    metrics.save_results_table(pd.DataFrame(audits), config.DATASET_DURATION_AUDIT_TABLE)

    temporal_rows: List[Dict] = []
    if config.DATA_PATH.exists():
        df = pd.read_csv(config.DATA_PATH)
        temporal_rows = _split_temporal_rows(df)
        metrics.save_results_table(
            pd.DataFrame(temporal_rows), config.DATASET_TEMPORAL_SPLIT_TABLE
        )

    primary = audits[0]
    lines = [
        "Dataset Duration Audit Report",
        "=" * 50,
        "",
        f"Primary dataset: {primary['dataset_name']}",
        f"  File: {primary['file_path']}",
        f"  First timestamp: {primary['first_timestamp']}",
        f"  Last timestamp: {primary['last_timestamp']}",
        f"  Unique calendar days: {primary['unique_calendar_days']}",
        f"  Dates covered: {primary['dates_covered']}",
        f"  Rows per day (mean/min/max): {primary['rows_per_day_mean']} / "
        f"{primary['rows_per_day_min']} / {primary['rows_per_day_max']}",
        f"  Total rows: {primary['total_rows']}",
        f"  Missing date gaps: {primary['missing_dates_gaps']}",
        f"  Classification: {primary['classification']}",
        f"  Repeated day pattern: {primary['repeated_day_pattern_detected']}",
        f"  PCAP files found: {pcap_count}",
        "",
    ]
    if len(audits) > 1:
        synth = audits[1]
        lines.extend(
            [
                f"Synthetic extension: {synth['dataset_name']}",
                f"  Unique calendar days: {synth['unique_calendar_days']}",
                f"  Classification: {synth['classification']}",
                f"  Repeated day pattern: {synth['repeated_day_pattern_detected']}",
                f"  Notes: {synth['notes']}",
                "",
            ]
        )
    if temporal_rows:
        lines.append("Chronological split (primary):")
        for row in temporal_rows:
            lines.append(
                f"  {row['Split']}: {row['Date range']} | rows={row['Rows']} | "
                f"sequences={row['Sequences']} | {row['Purpose']}"
            )

    write_text_log(config.DATASET_DURATION_REPORT, "\n".join(lines))
    log_info(f"Duration audit saved to {config.DATASET_DURATION_AUDIT_TABLE}")
    return audits, temporal_rows
