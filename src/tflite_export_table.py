"""Extract TFLite export/compression rows for the proposed model."""

from __future__ import annotations

from typing import List

import pandas as pd

from . import config
from . import metrics
from .utils import log_info, log_step


def export_tflite_results_table() -> List[dict]:
    """Write tflite_export_results.csv from edge_efficiency_results.csv."""
    log_step("TFLITE", "Exporting TFLite compression table...")
    path = config.EDGE_EFFICIENCY_TABLE
    if not path.exists():
        log_info("TFLite export table skipped: edge_efficiency_results.csv missing.")
        return []

    rows_df = pd.read_csv(path)
    proposed = rows_df[rows_df["Model"] == config.PROPOSED_MODEL_NAME].copy()
    if proposed.empty:
        log_info("TFLite export table skipped: no proposed model rows.")
        return []

    keras_row = proposed[proposed["Model Version"].str.contains("FP32", case=False, na=False)]
    keras_row = keras_row[~keras_row["Model Version"].str.contains("TFLite", case=False, na=False)]
    if keras_row.empty:
        log_info("TFLite export table skipped: Keras FP32 row missing.")
        return []

    keras = keras_row.iloc[0]
    keras_size = float(keras["Model Size (MB)"])
    keras_rmse = float(keras["RMSE"])

    def _flex_required(version: str) -> str:
        return "No"

    def _format_label(version: str) -> str:
        if "Dynamic" in version:
            return "TFLite Dynamic"
        if "FP16" in version:
            return "TFLite FP16"
        if "TFLite" in version:
            return "TFLite FP32"
        return "Keras FP32"

    out_rows: List[dict] = [
        {
            "Model": config.PROPOSED_MODEL_NAME,
            "Format": "Keras FP32",
            "Size MB": round(keras_size, 4),
            "Size Reduction %": 0.0,
            "RMSE": round(keras_rmse, 4),
            "Export Status": "KERAS",
            "Flex Delegate Required": "No",
            "Notes": "Original saved model",
        }
    ]

    tflite_rows = proposed[proposed["Model Version"].str.contains("TFLite", case=False, na=False)]
    for _, r in tflite_rows.iterrows():
        size_mb = float(r["Model Size (MB)"])
        reduction = float(r.get("Size Reduction (%)", 0.0))
        if pd.isna(reduction) or reduction == 0.0:
            reduction = (1.0 - size_mb / keras_size) * 100.0 if keras_size > 0 else 0.0
        out_rows.append(
            {
                "Model": config.PROPOSED_MODEL_NAME,
                "Format": _format_label(str(r["Model Version"])),
                "Size MB": round(size_mb, 4),
                "Size Reduction %": round(reduction, 2),
                "RMSE": round(float(r["RMSE"]), 4),
                "Export Status": "TFLite",
                "Flex Delegate Required": _flex_required(str(r["Model Version"])),
                "Notes": str(r["Model Version"]),
            }
        )

    metrics.save_results_table(pd.DataFrame(out_rows), config.TFLITE_EXPORT_TABLE)
    return out_rows
