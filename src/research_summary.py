"""Auto-generated research summaries from experiment CSV outputs."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config
from .utils import log_info, write_text_log


def generate_ablation_interpretation(ablation_df: Optional[pd.DataFrame] = None) -> None:
    """Generate ablation interpretation from ablation_results.csv."""
    path = config.ABLATION_TABLE
    if ablation_df is None:
        if not path.exists():
            return
        ablation_df = pd.read_csv(path)

    if ablation_df.empty:
        return

    legacy_row = ablation_df[
        ablation_df["Variant"].str.contains("Legacy CNN-LSTM-Transformer", na=False)
    ]
    if legacy_row.empty:
        legacy_row = ablation_df.iloc[[-1]]
    legacy_rmse = float(legacy_row["RMSE"].iloc[0])

    best_idx = ablation_df["RMSE"].astype(float).idxmin()
    best_variant = ablation_df.loc[best_idx, "Variant"]
    best_rmse = float(ablation_df.loc[best_idx, "RMSE"])

    lines = [
        "Ablation Study Interpretation",
        "=" * 50,
        f"Lowest RMSE variant: {best_variant} (RMSE = {best_rmse:.4f})",
        "",
    ]

    component_map = {
        "Without CNN": "CNN",
        "Without LSTM": "LSTM",
        "Without Transformer": "Transformer",
    }
    for key, component in component_map.items():
        row = ablation_df[ablation_df["Variant"].str.contains(key, na=False)]
        if row.empty:
            continue
        rmse = float(row["RMSE"].iloc[0])
        if rmse < legacy_rmse:
            effect = f"improves RMSE by {legacy_rmse - rmse:.4f} compared with the legacy hybrid"
        elif rmse > legacy_rmse:
            effect = f"worsens RMSE by {rmse - legacy_rmse:.4f} compared with the legacy hybrid"
        else:
            effect = "has similar RMSE to the legacy hybrid"
        lines.append(f"Removing {component} {effect}.")

    if best_rmse < legacy_rmse:
        lines.append(
            "\nThe legacy CNN-LSTM-Transformer hybrid is NOT justified by accuracy alone on this dataset."
        )
    else:
        lines.append(
            "\nThe legacy hybrid achieves competitive accuracy among ablation variants."
        )

    # Edge recommendation: smallest model within 5% of best RMSE
    ablation_df = ablation_df.copy()
    ablation_df["RMSE"] = ablation_df["RMSE"].astype(float)
    threshold = best_rmse * 1.05
    competitive = ablation_df[ablation_df["RMSE"] <= threshold]
    if "Model Size (MB)" in competitive.columns:
        competitive = competitive.sort_values("Model Size (MB)")
        edge_pick = competitive.iloc[0]["Variant"]
        lines.append(
            f"\nEdge deployment recommendation: {edge_pick} offers the smallest model size "
            f"among variants within 5% of the best RMSE."
        )

    write_text_log(config.ABLATION_INTERPRETATION_LOG, "\n".join(lines))


def generate_final_research_summary() -> None:
    """Generate final research summary from forecasting and ablation CSVs."""
    forecast_path = config.FORECASTING_TABLE
    ablation_path = config.ABLATION_TABLE

    if not forecast_path.exists():
        log_info("Final summary skipped: forecasting results not found.")
        return

    df = pd.read_csv(forecast_path)
    df["RMSE"] = pd.to_numeric(df["RMSE"], errors="coerce")
    df["MAE"] = pd.to_numeric(df["MAE"], errors="coerce")
    df["Inference Time (ms)"] = pd.to_numeric(df.get("Inference Time (ms)"), errors="coerce")
    df["Model Size (MB)"] = pd.to_numeric(df.get("Model Size (MB)"), errors="coerce")

    best_rmse_row = df.loc[df["RMSE"].idxmin()]
    best_mae_row = df.loc[df["MAE"].idxmin()]
    fastest_row = df.loc[df["Inference Time (ms)"].idxmin()]

    dl_models = df[df["Model Size (MB)"].fillna(0) > 0]
    smallest_dl = dl_models.loc[dl_models["Model Size (MB)"].idxmin()] if not dl_models.empty else None

    proposed_name = config.PROPOSED_MODEL_NAME
    proposed_row = df[df["Model"] == proposed_name]
    lstm_row = df[df["Model"] == "LSTM"]
    cnn_lstm_row = df[df["Model"] == "CNN-LSTM"]

    simple_models = ["Persistence", "Rolling Mean", "EMA", "Ridge Regression", "Random Forest"]
    simple_df = df[df["Model"].isin(simple_models)]
    best_simple_rmse = float(simple_df["RMSE"].min()) if not simple_df.empty else float("nan")

    lines = [
        "Final Research Summary",
        "=" * 50,
        f"1. Best model by RMSE: {best_rmse_row['Model']} (RMSE = {best_rmse_row['RMSE']:.4f})",
        f"2. Best model by MAE: {best_mae_row['Model']} (MAE = {best_mae_row['MAE']:.4f})",
        f"3. Fastest model by inference time: {fastest_row['Model']} "
        f"({fastest_row['Inference Time (ms)']:.4f} ms/sample)",
    ]

    if smallest_dl is not None:
        lines.append(
            f"4. Smallest deep learning model: {smallest_dl['Model']} "
            f"({smallest_dl['Model Size (MB)']:.4f} MB)"
        )

    if not proposed_row.empty and not lstm_row.empty:
        p_rmse = float(proposed_row["RMSE"].iloc[0])
        l_rmse = float(lstm_row["RMSE"].iloc[0])
        diff = abs(p_rmse - l_rmse)
        comp = "better" if p_rmse < l_rmse else "worse"
        lines.append(
            f"5. Proposed vs LSTM: proposed was {comp} by {diff:.4f} RMSE "
            f"(Proposed={p_rmse:.4f}, LSTM={l_rmse:.4f})"
        )

    if not proposed_row.empty and not cnn_lstm_row.empty:
        p_rmse = float(proposed_row["RMSE"].iloc[0])
        c_rmse = float(cnn_lstm_row["RMSE"].iloc[0])
        diff = abs(p_rmse - c_rmse)
        comp = "better" if p_rmse < c_rmse else "worse"
        lines.append(
            f"6. Proposed vs CNN-LSTM: proposed was {comp} by {diff:.4f} RMSE"
        )

    if not proposed_row.empty and not np.isnan(best_simple_rmse):
        p_rmse = float(proposed_row["RMSE"].iloc[0])
        comp = "better" if p_rmse < best_simple_rmse else "worse"
        lines.append(
            f"7. Proposed vs best simple baseline: proposed was {comp} "
            f"(Proposed RMSE={p_rmse:.4f}, best simple RMSE={best_simple_rmse:.4f})"
        )

    if ablation_path.exists():
        ablation_df = pd.read_csv(ablation_path)
        generate_ablation_interpretation(ablation_df)
        legacy_row = ablation_df[
            ablation_df["Variant"].str.contains("Legacy CNN-LSTM-Transformer", na=False)
        ]
        no_tr = ablation_df[ablation_df["Variant"].str.contains("Without Transformer", na=False)]
        if not legacy_row.empty and not no_tr.empty:
            legacy_rmse = float(legacy_row["RMSE"].iloc[0])
            no_tr_rmse = float(no_tr["RMSE"].iloc[0])
            effect = "improved" if no_tr_rmse < legacy_rmse else "worsened"
            lines.append(
                f"8. Transformer ablation: removing Transformer {effect} RMSE "
                f"(Legacy={legacy_rmse:.4f}, Without Transformer={no_tr_rmse:.4f})"
            )

    lines.append(f"9. Best model recommendation for accuracy: {best_rmse_row['Model']}")
    if smallest_dl is not None:
        lines.append(
            f"10. Best model recommendation for edge deployment: {smallest_dl['Model']} "
            f"(smallest DL model size with competitive metrics)"
        )
    else:
        lines.append(f"10. Best model recommendation for edge deployment: {fastest_row['Model']}")

    lines.extend([
        "",
        "11. Caution: Simulation results are analytical and based on extracted traffic demand. "
        "They are not live network deployment measurements.",
        "",
        _build_conclusion_sentence(df, proposed_name, best_rmse_row["Model"]),
    ])

    write_text_log(config.FINAL_SUMMARY_LOG, "\n".join(lines))


def _build_conclusion_sentence(df: pd.DataFrame, proposed_name: str, best_model: str) -> str:
    proposed_row = df[df["Model"] == proposed_name]
    if proposed_row.empty:
        return "The proposed model results were not available for automatic conclusion."

    p_rmse = float(proposed_row["RMSE"].iloc[0])
    if best_model == proposed_name:
        return (
            f"The proposed CNN-LSTM achieved the best RMSE ({p_rmse:.4f}) "
            f"under the current lookback setting (L={config.LOOKBACK})."
        )

    lstm_row = df[df["Model"] == "LSTM"]
    if not lstm_row.empty:
        l_rmse = float(lstm_row["RMSE"].iloc[0])
        diff = abs(p_rmse - l_rmse)
        comp = "better" if p_rmse < l_rmse else "worse"
        return (
            f"The best RMSE was achieved by {best_model}. The proposed CNN-LSTM "
            f"achieved RMSE = {p_rmse:.4f}. Compared with LSTM, the proposed model was {comp} "
            f"by {diff:.4f}. See ablation_interpretation.txt for legacy hybrid component effects."
        )

    return (
        f"The best RMSE was achieved by {best_model}. The proposed model achieved RMSE = {p_rmse:.4f}."
    )
