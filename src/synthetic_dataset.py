"""Generate a 30-day synthetic extension of the real traffic time-series capture."""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config
from .data_loader import load_dataset_from_path
from .utils import log_info, log_step, set_seeds


NOISE_COLUMNS = ["throughput_mbps", "bytes", "packets"]


def _split_by_calendar_day(df: pd.DataFrame) -> List[pd.DataFrame]:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    dates = sorted(df["timestamp"].dt.date.unique())
    return [df.loc[df["timestamp"].dt.date == day].copy() for day in dates]


def _shift_timestamps(segment: pd.DataFrame, target_date: pd.Timestamp) -> pd.DataFrame:
    seg = segment.copy()
    seg["timestamp"] = pd.to_datetime(seg["timestamp"])
    time_of_day = seg["timestamp"] - seg["timestamp"].dt.normalize()
    seg["timestamp"] = target_date + time_of_day
    return seg


def _apply_noise(segment: pd.DataFrame, rng: np.random.Generator, bounds: Dict[str, float]) -> pd.DataFrame:
    seg = segment.copy()
    factor = 1.0 + rng.normal(0.0, config.SYNTHETIC_NOISE_STD, size=len(seg))
    factor = np.clip(factor, 0.85, 1.15)

    for col in NOISE_COLUMNS:
        if col not in seg.columns:
            continue
        seg[col] = pd.to_numeric(seg[col], errors="coerce").fillna(0.0) * factor
        if col == "throughput_mbps":
            seg[col] = seg[col].clip(bounds["throughput_min"], bounds["throughput_max"])
        elif col == "packets":
            seg[col] = np.maximum(seg[col].round().astype(np.int64), 0)
        elif col == "bytes":
            seg[col] = np.maximum(seg[col].round().astype(np.int64), 0)

    if "tcp_packets" in seg.columns and "packets" in seg.columns:
        total = seg["packets"].replace(0, np.nan)
        tcp_ratio = (seg["tcp_packets"] / total).fillna(0.0)
        seg["tcp_packets"] = np.maximum((seg["packets"] * tcp_ratio).round().astype(np.int64), 0)
    if "udp_packets" in seg.columns and "packets" in seg.columns:
        total = seg["packets"].replace(0, np.nan)
        udp_ratio = (seg["udp_packets"] / total).fillna(0.0)
        seg["udp_packets"] = np.maximum((seg["packets"] * udp_ratio).round().astype(np.int64), 0)

    return seg


def _recompute_targets(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    out = df.copy()
    if "throughput_mbps" in out.columns:
        out[target_col] = out["throughput_mbps"].shift(-1)
        out.loc[out.index[-1], target_col] = out["throughput_mbps"].iloc[-1]
    if "target_next_bytes" in out.columns and "bytes" in out.columns:
        out["target_next_bytes"] = out["bytes"].shift(-1)
        out.loc[out.index[-1], "target_next_bytes"] = out["bytes"].iloc[-1]
    return out


def generate_synthetic_30d(force: bool = False) -> Dict:
    """
    Build a cyclically extended 30-day synthetic corpus from the real capture.

    Returns metadata dict written alongside the CSV.
    """
    set_seeds()
    config.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if config.SYNTHETIC_30D_PATH.exists() and not force:
        if config.SYNTHETIC_30D_METADATA_PATH.exists():
            return json.loads(config.SYNTHETIC_30D_METADATA_PATH.read_text(encoding="utf-8"))
        log_info("Synthetic 30-day CSV exists; metadata missing, regenerating metadata only skipped.")

    log_step("SYNTH", "Generating 30-day synthetic dataset from real capture...")
    df, target_col, feature_cols, _ = load_dataset_from_path(config.DATA_PATH)
    if "timestamp" not in df.columns:
        raise ValueError("Synthetic generation requires a timestamp column.")

    day_segments = _split_by_calendar_day(df)
    if not day_segments:
        raise ValueError("No calendar-day segments found in source dataset.")

    bounds = {
        "throughput_min": float(df["throughput_mbps"].min()),
        "throughput_max": float(df["throughput_mbps"].max()),
    }
    rng = np.random.default_rng(config.SEED)
    base_date = pd.Timestamp(df["timestamp"].min()).normalize()
    source_start = str(pd.to_datetime(df["timestamp"].min()))
    source_end = str(pd.to_datetime(df["timestamp"].max()))

    parts: List[pd.DataFrame] = []
    for day_index in range(config.SYNTHETIC_DAYS):
        segment = day_segments[day_index % len(day_segments)]
        target_date = base_date + pd.Timedelta(days=day_index)
        block = _shift_timestamps(segment, target_date)
        block = _apply_noise(block, rng, bounds)
        parts.append(block)

    synthetic = pd.concat(parts, ignore_index=True)
    synthetic = synthetic.sort_values("timestamp").reset_index(drop=True)
    synthetic = _recompute_targets(synthetic, target_col)

    for col in feature_cols:
        if col in synthetic.columns:
            synthetic[col] = pd.to_numeric(synthetic[col], errors="coerce").fillna(0.0)

    synthetic.to_csv(config.SYNTHETIC_30D_PATH, index=False)

    metadata = {
        "method": "block_cyclic_day_extension",
        "description": (
            "Synthetic temporal extension: each calendar day from the real capture "
            "is repeated cyclically for 30 days with small multiplicative noise."
        ),
        "source_dataset": str(config.DATA_PATH),
        "source_rows": int(len(df)),
        "source_timestamp_start": source_start,
        "source_timestamp_end": source_end,
        "source_calendar_days": len(day_segments),
        "synthetic_days": config.SYNTHETIC_DAYS,
        "synthetic_rows": int(len(synthetic)),
        "synthetic_timestamp_start": str(synthetic["timestamp"].min()),
        "synthetic_timestamp_end": str(synthetic["timestamp"].max()),
        "noise_std": config.SYNTHETIC_NOISE_STD,
        "noise_columns": NOISE_COLUMNS,
        "seed": config.SEED,
        "target_column": target_col,
        "feature_columns": feature_cols,
        "is_synthetic": True,
        "paper_note": (
            "Not equivalent to 30 days of independent field capture; "
            "use as secondary scalability evaluation only."
        ),
    }
    config.SYNTHETIC_30D_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    log_info(
        f"Synthetic dataset written: {len(synthetic):,} rows -> {config.SYNTHETIC_30D_PATH}"
    )
    return metadata
