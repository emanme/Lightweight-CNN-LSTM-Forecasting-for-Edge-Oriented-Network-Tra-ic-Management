"""Main entry point for the network traffic prediction research pipeline."""

import argparse
import pickle
from typing import Dict, List, Optional

from src import config
from src import metrics
from src.ablation_study import run_ablation_study
from src.cross_day_eval import run_cross_day_eval
from src.data_loader import load_dataset, summarize_dataset
from src.dataset_audit import run_dataset_audit
from src.dataset_duration_audit import run_dataset_duration_audit
from src.edge_device_benchmark import run_edge_device_benchmark
from src.edge_efficiency import run_edge_efficiency
from src.lookback_sensitivity import run_lookback_sensitivity
from src.preprocessing import prepare_data
from src.project_vs_no_project import run_project_simulation
from src.research_summary import generate_final_research_summary
from src.seed_stability import run_seed_stability
from src.manuscript_consistency_checker import run_manuscript_consistency_check
from src.reference_audit import run_reference_audit
from src.significance_tests import run_significance_tests
from src.synthetic_30d_eval import run_synthetic_30d_eval
from src.tflite_export_table import export_tflite_results_table
from src.sync_lookback import sync_lookback_primary_rows
from src.train_baselines import train_baselines
from src.train_proposed import train_proposed
from src.utils import (
    bootstrap_dataset,
    ensure_dirs,
    log_done,
    log_info,
    log_step,
    log_warning,
    safe_run,
    set_seeds,
    suppress_noisy_warnings,
)
from src.visualization import generate_all_charts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Network traffic prediction research pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "all", "baselines", "proposed", "ablation", "edge", "simulation",
            "lookback", "seeds", "significance", "crossday", "edgehw", "extended",
            "synthetic30d", "checkpaper", "auditdataset", "auditreferences",
        ],
        default="all",
        help="Pipeline mode to run",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached preprocessing",
    )
    return parser.parse_args()


def load_or_prepare_data(use_cache: bool = True) -> Dict:
    cache_path = config.LOGS_DIR / "preprocessed.pkl"
    load_meta = {}

    if use_cache and cache_path.exists() and not getattr(load_or_prepare_data, "_force_refresh", False):
        with cache_path.open("rb") as file:
            cached = pickle.load(file)
        if isinstance(cached, dict) and "prepared" in cached:
            return cached["prepared"]

    log_step("1", "Loading dataset...")
    if not bootstrap_dataset():
        raise SystemExit(1)

    df, target_col, feature_cols, load_meta = load_dataset()

    log_step("1A", "Auditing dataset quality...")
    run_dataset_audit(df, df, target_col, feature_cols, prepared=None, **{
        "rows_removed": load_meta.get("rows_removed", 0),
        "missing_before": load_meta.get("missing_before", 0),
        "missing_after": load_meta.get("missing_after", 0),
    })

    log_step("2", "Preparing features and target...")
    summary = summarize_dataset(df, target_col, feature_cols)
    log_info(f"Dataset summary: {summary['rows']} rows, {summary['features']} features.")

    log_step("3", "Creating train/validation/test split...")
    prepared = prepare_data(df, target_col, feature_cols)
    log_info("Chronological split completed.")

    run_dataset_audit(
        df, df, target_col, feature_cols, prepared=prepared,
        rows_removed=load_meta.get("rows_removed", 0),
        missing_before=load_meta.get("missing_before", 0),
        missing_after=load_meta.get("missing_after", 0),
    )

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as file:
        pickle.dump({"prepared": prepared, "df": df, "target_col": target_col,
                     "feature_cols": feature_cols, "load_meta": load_meta}, file)

    return prepared


def save_forecasting_table(results: List[Dict]) -> None:
    df = metrics.results_to_dataframe(results, table_type="forecast")
    metrics.save_results_table(df, config.FORECASTING_TABLE)


def run_pipeline(mode: str = "all", use_cache: bool = True) -> None:
    set_seeds()
    suppress_noisy_warnings()
    ensure_dirs()

    if mode == "lookback":
        log_step("LB", "Lookback sensitivity mode...")
        df, target_col, feature_cols, _ = load_dataset()
        safe_run(run_lookback_sensitivity, "Lookback sensitivity", None, df, target_col, feature_cols)
        sync_lookback_primary_rows()
        safe_run(generate_all_charts, "Charts", None, [], [], None, [], {})
        log_done()
        return

    if mode == "seeds":
        prepared = load_or_prepare_data(use_cache=use_cache)
        safe_run(run_seed_stability, "Seed stability", [], prepared)
        safe_run(run_significance_tests, "Significance tests", [])
        log_done()
        return

    if mode == "significance":
        safe_run(run_significance_tests, "Significance tests", [])
        log_done()
        return

    if mode == "crossday":
        safe_run(run_cross_day_eval, "Cross-day evaluation", [])
        log_done()
        return

    if mode == "edgehw":
        prepared = load_or_prepare_data(use_cache=use_cache)
        safe_run(run_edge_device_benchmark, "Edge device benchmark", [], prepared)
        log_done()
        return

    if mode == "synthetic30d":
        safe_run(run_synthetic_30d_eval, "Synthetic 30-day evaluation", [])
        log_done()
        return

    if mode == "auditdataset":
        run_dataset_duration_audit()
        log_done()
        return

    if mode == "auditreferences":
        ok, _ = run_reference_audit()
        if not ok:
            log_warning("Reference audit failed. See results/logs/reference_audit_report.txt")
            raise SystemExit(1)
        log_info("Reference audit passed.")
        log_done()
        return

    if mode == "checkpaper":
        run_dataset_duration_audit()
        ref_ok, _ = run_reference_audit()
        if not ref_ok:
            log_warning("Reference audit failed. See results/logs/reference_audit_report.txt")
            raise SystemExit(1)
        ok = run_manuscript_consistency_check()
        if not ok:
            log_warning("Manuscript consistency check failed. See results/logs/manuscript_consistency_report.txt")
            raise SystemExit(1)
        log_info("Manuscript consistency check passed.")
        log_done()
        return

    prepared = load_or_prepare_data(use_cache=use_cache)

    forecasting_results: List[Dict] = []
    predictions_map: Dict[str, Dict] = {}
    model_registry: Dict[str, Dict] = {}
    ablation_results: List[Dict] = []
    proposed_bundle: Optional[Dict] = None
    simulation_results: List[Dict] = []

    if mode in {"all", "baselines"}:
        baseline_results, preds, registry = safe_run(
            train_baselines, "Baseline model training", ([], {}, {}), prepared,
        ) or ([], {}, {})
        forecasting_results.extend(baseline_results)
        predictions_map.update(preds)
        model_registry.update(registry)

    if mode in {"all", "proposed", "ablation", "edge", "simulation"}:
        log_step("9", f"Training {config.PROPOSED_MODEL_NAME}...")
        proposed_result, proposed_bundle, proposed_registry = safe_run(
            train_proposed, "Proposed model training", (None, None, {}), prepared,
        ) or (None, None, {})
        if proposed_result is not None:
            if mode in {"all", "proposed"}:
                forecasting_results.append(proposed_result)
            predictions_map[config.PROPOSED_MODEL_NAME] = {
                "y_true": proposed_result["y_true"],
                "y_pred": proposed_result["y_pred"],
                "model": proposed_bundle.get("model") if proposed_bundle else None,
                "model_type": "keras",
                "model_path": proposed_bundle.get("model_path") if proposed_bundle else None,
            }
            model_registry[config.PROPOSED_MODEL_NAME] = proposed_registry

    if mode in {"all", "baselines", "proposed"} and forecasting_results:
        save_forecasting_table(forecasting_results)

    if mode in {"all", "ablation"}:
        log_step("10", "Running ablation study...")
        ablation_results = safe_run(run_ablation_study, "Ablation study", [], prepared) or []

    if mode in {"all", "edge"}:
        log_step("11", "Running edge efficiency analysis...")
        if not model_registry and proposed_bundle is None:
            _, proposed_bundle, proposed_registry = safe_run(
                train_proposed, "Proposed reload", (None, None, {}), prepared,
            ) or (None, None, {})
            if proposed_registry:
                model_registry[config.PROPOSED_MODEL_NAME] = proposed_registry
        safe_run(
            run_edge_efficiency, "Edge efficiency analysis", [],
            prepared, model_registry, proposed_bundle,
        )
        safe_run(export_tflite_results_table, "TFLite export table", [])

    if mode in {"all", "simulation"}:
        log_step("12", "Running with-project vs without-project simulation...")
        if proposed_bundle is None:
            _, proposed_bundle, _ = safe_run(
                train_proposed, "Proposed reload for simulation", (None, None, {}), prepared,
            ) or (None, None, {})
        simulation_results, _ = safe_run(
            run_project_simulation, "Project simulation", ([], []),
            proposed_bundle, predictions_map, prepared,
        ) or ([], [])

    if mode in {"all", "baselines", "proposed", "ablation", "simulation"}:
        log_step("13", "Generating charts...")
        safe_run(
            generate_all_charts, "Chart generation", None,
            forecasting_results, ablation_results, proposed_bundle,
            simulation_results, predictions_map,
        )

    if mode in {"all", "baselines", "proposed", "ablation"}:
        log_step("14", "Generating final research summary...")
        safe_run(generate_final_research_summary, "Final research summary", None)

    if mode in {"all", "extended"}:
        log_step("15", "Syncing lookback table with primary benchmark...")
        sync_lookback_primary_rows()

    if mode == "extended":
        log_step("16", "Running cross-day evaluation...")
        safe_run(run_cross_day_eval, "Cross-day evaluation", [])
        log_step("17", "Running seed stability (5 seeds x 3 models; expect 1-2 hours)...")
        safe_run(run_seed_stability, "Seed stability", [], prepared)
        safe_run(run_significance_tests, "Significance tests", [])
        log_step("18", "Running edge-device TFLite benchmark...")
        safe_run(run_edge_device_benchmark, "Edge device benchmark", [], prepared)
        log_step("19", "Running 30-day synthetic extension evaluation...")
        safe_run(run_synthetic_30d_eval, "Synthetic 30-day evaluation", [])

    if mode == "all":
        log_step("CHK", "Running manuscript consistency check...")
        if not run_manuscript_consistency_check():
            log_warning("Manuscript consistency check failed. Run: python main.py --mode checkpaper")

    log_done()


def main() -> None:
    args = parse_args()
    try:
        run_pipeline(mode=args.mode, use_cache=not args.no_cache)
    except FileNotFoundError as exc:
        print(str(exc))
        raise SystemExit(1) from exc
    except ValueError as exc:
        log_warning(str(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
