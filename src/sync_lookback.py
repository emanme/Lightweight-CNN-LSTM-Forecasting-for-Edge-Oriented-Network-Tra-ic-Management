"""Sync primary benchmark metrics into lookback sensitivity table at L=LOOKBACK."""

from __future__ import annotations

import pandas as pd

from . import config
from .utils import log_info


PRIMARY_MODELS = ["LSTM", "CNN-LSTM", config.PROPOSED_MODEL_NAME]


def sync_lookback_primary_rows() -> None:
    """Upsert main-run forecasting metrics into lookback_sensitivity_results.csv."""
    forecast_path = config.FORECASTING_TABLE
    lookback_path = config.LOOKBACK_SENSITIVITY_TABLE

    if not forecast_path.exists():
        log_info("Lookback sync skipped: forecasting results not found.")
        return

    forecast_df = pd.read_csv(forecast_path)
    primary = forecast_df[forecast_df["Model"].isin(PRIMARY_MODELS)].copy()
    if primary.empty:
        return

    if lookback_path.exists():
        lb_df = pd.read_csv(lookback_path)
    else:
        lb_df = pd.DataFrame(
            columns=["Lookback", "Model", "RMSE", "MAE", "R2", "Inference Time (ms)"]
        )

    lb_df = lb_df[
        ~(
            (lb_df["Lookback"].astype(int) == config.LOOKBACK)
            & (lb_df["Model"].isin(PRIMARY_MODELS))
        )
    ]

    new_rows = []
    for _, row in primary.iterrows():
        new_rows.append(
            {
                "Lookback": config.LOOKBACK,
                "Model": row["Model"],
                "RMSE": row["RMSE"],
                "MAE": row["MAE"],
                "R2": row["R2"],
                "Inference Time (ms)": row.get("Inference Time (ms)"),
            }
        )

    lb_df = pd.concat([lb_df, pd.DataFrame(new_rows)], ignore_index=True)
    lb_df = lb_df.sort_values(["Lookback", "Model"]).reset_index(drop=True)
    lb_df.to_csv(lookback_path, index=False)
    log_info(
        f"Synced {len(new_rows)} primary benchmark rows into lookback table at L={config.LOOKBACK}."
    )
