"""Validate manuscript tables and prose against pipeline CSV outputs."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import List

from . import config
from .reference_audit import (
    BIB_PATH,
    CITE_RE,
    MAX_YEAR,
    MIN_YEAR,
    OLD_TO_NEW,
    _parse_bib,
)

PAPER_DIR = config.PROJECT_ROOT / "paper"
SECTIONS_DIR = PAPER_DIR / "sections"
TABLES_DIR = PAPER_DIR / "tables"

FORBIDDEN_PATTERNS = [
    "pending",
    "populate this table",
    "fill manually",
    "run script",
    "benchmark_tflite_physical.py on each board",
]

FORBIDDEN_DRAFT_NAMES = ["paperv2", "paper v2", "paper-v2", "draft pipeline"]
STALE_ABLATION_NUMBERS = ["5.7886", "5.9192", "0.1306"]


def _primary_duration_audit() -> dict | None:
    rows = _read_csv_rows(config.DATASET_DURATION_AUDIT_TABLE)
    return next((r for r in rows if r.get("dataset_name") == "primary"), None)


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return list(csv.DictReader(path.open(encoding="utf-8")))


def _section_text() -> str:
    parts = [_read_text(PAPER_DIR / "main.tex")]
    for path in sorted(SECTIONS_DIR.glob("*.tex")):
        parts.append(_read_text(path))
    return "\n".join(parts)


def _table_tex_text() -> str:
    parts = []
    if TABLES_DIR.exists():
        for path in sorted(TABLES_DIR.glob("*.tex")):
            parts.append(_read_text(path))
    return "\n".join(parts)


def _physical_edge_complete() -> bool:
    path = config.EDGE_DEVICE_MANUAL_TABLE
    if not path.exists():
        return False
    rows = _read_csv_rows(path)
    for device in config.PHYSICAL_EDGE_DEVICES:
        match = [r for r in rows if r.get("Device") == device]
        if not match:
            return False
        mean_val = match[0].get("Mean ms", "")
        if not str(mean_val).strip():
            return False
    return True


def run_manuscript_consistency_check() -> bool:
    """Run consistency checks; return True if all pass."""
    issues: List[str] = []
    prose = _section_text()
    tables_tex = _table_tex_text()
    combined = prose + "\n" + tables_tex

    # 1. Forecasting best RMSE/MAE vs prose
    forecast_rows = _read_csv_rows(config.FORECASTING_TABLE)
    if forecast_rows:
        best_rmse = min(forecast_rows, key=lambda r: float(r["RMSE"]))
        best_mae = min(forecast_rows, key=lambda r: float(r["MAE"]))
        rmse_val = f"{float(best_rmse['RMSE']):.4f}"
        mae_val = f"{float(best_mae['MAE']):.4f}"
        if rmse_val not in combined:
            issues.append(f"Best RMSE {rmse_val} ({best_rmse['Model']}) not found in manuscript.")
        if mae_val not in combined:
            issues.append(f"Best MAE {mae_val} ({best_mae['Model']}) not found in manuscript.")

    # 2. Ablation stale numbers
    results_tex = _read_text(SECTIONS_DIR / "06_results.tex")
    ablation_tex = _read_text(SECTIONS_DIR / "07_ablation.tex")
    ablation_combined = results_tex + ablation_tex
    for stale in STALE_ABLATION_NUMBERS:
        if stale in ablation_combined:
            issues.append(f"Stale ablation value {stale} still in results/ablation text.")

    ablation_rows = _read_csv_rows(config.ABLATION_TABLE)
    if ablation_rows and ablation_tex:
        wot = next((r for r in ablation_rows if "Without Transformer" in r.get("Variant", "")), None)
        legacy = next((r for r in ablation_rows if "Legacy" in r.get("Variant", "")), None)
        if wot and f"{float(wot['RMSE']):.4f}" not in ablation_combined:
            issues.append("Ablation w/o Transformer RMSE missing from ablation section.")
        if legacy and f"{float(legacy['RMSE']):.4f}" not in ablation_combined:
            issues.append("Legacy hybrid RMSE missing from ablation section.")

    # 3. Statistical consistency
    sig_rows = _read_csv_rows(config.SIGNIFICANCE_TABLE)
    bootstrap_row = next(
        (r for r in sig_rows if "Bootstrap RMSE" in r.get("Test", "")), None
    )
    if bootstrap_row:
        try:
            mean_diff = float(bootstrap_row.get("Statistic", ""))
            notes = bootstrap_row.get("Notes", "")
            favors_proposed = "Favors: Proposed" in notes
            favors_cnn = "Favors: CNN-LSTM" in notes
            if mean_diff < 0 and favors_cnn:
                issues.append(
                    "Bootstrap RMSE diff is negative (favors Proposed) but Notes say Favors: CNN-LSTM."
                )
            elif mean_diff > 0 and favors_proposed:
                issues.append(
                    "Bootstrap RMSE diff is positive (favors CNN-LSTM) but Notes say Favors: Proposed."
                )
        except ValueError:
            pass

    discussion = _read_text(SECTIONS_DIR / "10_discussion.tex") + _read_text(
        SECTIONS_DIR / "11_conclusion.tex"
    )
    if bootstrap_row and "Favors: Proposed" in bootstrap_row.get("Notes", ""):
        if re.search(
            r"paired test.*favors the standard CNN--LSTM",
            discussion,
            re.IGNORECASE,
        ):
            issues.append(
                "Conclusion/discussion claims paired tests uniformly favor CNN-LSTM but bootstrap favors Proposed."
            )

    if sig_rows and "not statistically decisive" in combined.lower():
        sig_pvals = []
        for r in sig_rows:
            p = str(r.get("p-value", ""))
            try:
                sig_pvals.append(float(p))
            except ValueError:
                pass
        if any(p < 0.05 for p in sig_pvals):
            issues.append(
                "Manuscript says 'not statistically decisive' but significance_tests.csv has p < 0.05."
            )

    # 4. Forbidden placeholder strings in tables/sections
    for pattern in FORBIDDEN_PATTERNS:
        if pattern.lower() in tables_tex.lower():
            issues.append(f"Forbidden placeholder phrase in tables: '{pattern}'.")

    # 5. Abstract significance claims vs table
    abstract = _read_text(SECTIONS_DIR / "00_abstract.tex")
    if not sig_rows and any(k in abstract.lower() for k in ("wilcoxon", "significance", "pairwise test")):
        issues.append("Abstract mentions significance tests but significance_tests.csv is empty.")

    # 6. Edge device claims vs data
    if not _physical_edge_complete():
        if "tab:edgedevice" in prose and "appendix" not in prose.lower():
            if re.search(r"\\ref\{tab:edgedevice\}", prose):
                issues.append("Manuscript references tab:edgedevice but physical benchmark data is incomplete.")
        if "Table XVII" in combined or "tab_edge_device" in tables_tex:
            edge_path = TABLES_DIR / "tab_edge_device.tex"
            if edge_path.exists():
                issues.append("tab_edge_device.tex exists but physical edge data is not populated.")

    # 7. Synthetic labeling
    synth_table = _read_text(TABLES_DIR / "tab_synthetic_30d.tex")
    if synth_table:
        caption_lower = synth_table.lower()
        if not any(k in caption_lower for k in ("synthetic", "scalability", "not independent")):
            issues.append("Synthetic 30d table caption lacks synthetic/scalability disclaimer.")
        if "\\input{tables/tab_synthetic_30d}" in _read_text(SECTIONS_DIR / "06_results.tex"):
            issues.append("Synthetic 30d table still in main results section; should be appendix only.")

    # 8. TFLite table should exist when edge results exist
    edge_rows = _read_csv_rows(config.EDGE_EFFICIENCY_TABLE)
    has_tflite = any("TFLite" in str(r.get("Model Version", "")) for r in edge_rows)
    if has_tflite and not (TABLES_DIR / "tab_tflite_export.tex").exists():
        issues.append("TFLite export data exists but tab_tflite_export.tex is missing.")

    # 9. Lookback table should not include w/o Transformer column
    lookback_tex = _read_text(TABLES_DIR / "tab_lookback.tex")
    if lookback_tex and re.search(r"w/o Trans\.\\|Without Transformer &", lookback_tex):
        issues.append(
            "tab_lookback.tex still includes w/o Transformer column; remove per ablation protocol."
        )

    # 10. No draft project naming in manuscript
    for name in FORBIDDEN_DRAFT_NAMES:
        if name.lower() in prose.lower():
            issues.append(f"Manuscript contains draft project name: '{name}'.")

    # 11. Dataset duration claims vs audit
    primary_audit = _primary_duration_audit()
    abstract = _read_text(SECTIONS_DIR / "00_abstract.tex")
    dataset_tex = _read_text(SECTIONS_DIR / "03_dataset_audit.tex")
    if primary_audit:
        unique_days = int(float(primary_audit.get("unique_calendar_days", 0)))
        if unique_days < 30:
            false_30d = re.search(
                r"(?:approximately|about|over|across)\s+30\s+day|30\s+days?\s+of\s+(?:real|capture|captured)",
                combined,
                re.IGNORECASE,
            )
            if false_30d and "synthetic" not in false_30d.group(0).lower():
                issues.append(
                    "Manuscript claims ~30 days of real capture but audit shows "
                    f"{unique_days} unique calendar days."
                )
            if re.search(r"real\s+30[- ]day", combined, re.IGNORECASE):
                issues.append("Manuscript says 'real 30-day' but primary audit is not 30 unique days.")
        if "three day" not in abstract.lower() and "three-day" not in abstract.lower():
            if unique_days == 3:
                issues.append("Abstract should state three-day capture for primary dataset.")
        start = str(primary_audit.get("first_timestamp", ""))[:10]
        end = str(primary_audit.get("last_timestamp", ""))[:10]
        if start and end:
            if start not in dataset_tex or end[:10] not in dataset_tex:
                issues.append(
                    f"Dataset section dates ({start} to {end}) do not match duration audit."
                )

    # 12. Synthetic honesty in primary sections
    main_results = _read_text(SECTIONS_DIR / "06_results.tex")
    if re.search(r"synthetic.*external validation|real captured.*30 day", main_results, re.IGNORECASE):
        issues.append("Main results section mislabels synthetic data as real or external validation.")

    # 13. Table I vs Table II train row counts
    dataset_summary = _read_csv_rows(config.DATASET_SUMMARY_TABLE)
    temporal_rows = _read_csv_rows(config.DATASET_TEMPORAL_SPLIT_TABLE)
    if dataset_summary and temporal_rows:
        summary_train = str(dataset_summary[0].get("train_rows", "")).strip()
        train_temporal = next((r for r in temporal_rows if r.get("Split") == "Train"), None)
        if train_temporal:
            temporal_train = str(train_temporal.get("Rows", "")).strip()
            if summary_train and temporal_train and summary_train != temporal_train:
                issues.append(
                    f"Train row mismatch: dataset_summary={summary_train} "
                    f"vs dataset_temporal_split={temporal_train}."
                )

    # 14. Edge inference prose vs forecasting table (conference layout)
    edge_tex = (
        results_tex
        + _read_text(SECTIONS_DIR / "08_edge_efficiency.tex")
        + _read_text(SECTIONS_DIR / "10_discussion.tex")
    )
    if forecast_rows:
        for model_name in ("CNN-LSTM", config.PROPOSED_MODEL_NAME):
            match = next((r for r in forecast_rows if r.get("Model") == model_name), None)
            if not match:
                continue
            inf_val = f"{float(match['Inference Time (ms)']):.4f}"
            if inf_val not in edge_tex:
                issues.append(
                    f"Inference time {inf_val} ms for {model_name} missing from results prose/tables."
                )

    # 15. Stale paper/figures vs results/charts
    charts_dir = config.CHARTS_DIR
    figures_dir = PAPER_DIR / "figures"
    if charts_dir.exists() and figures_dir.exists():
        for chart in charts_dir.glob("*.png"):
            paper_copy = figures_dir / chart.name
            if not paper_copy.exists():
                issues.append(f"Missing paper figure copy: {chart.name}")
            elif paper_copy.stat().st_mtime < chart.stat().st_mtime - 1:
                issues.append(f"Stale paper figure (older than chart): {chart.name}")

    # 16. Reference year range and citation integrity
    ref_report_path = config.LOGS_DIR / "reference_audit_report.txt"
    if ref_report_path.exists():
        ref_report = ref_report_path.read_text(encoding="utf-8")
        if "PASS: All references are from 2021-2026." not in ref_report:
            issues.append("Reference audit report does not PASS (2021-2026 rule).")
    elif BIB_PATH.exists():
        issues.append("Reference audit report missing; run --mode auditreferences.")

    if BIB_PATH.exists():
        bib_entries = _parse_bib(BIB_PATH)
        bib_keys = {e["key"] for e in bib_entries}
        for entry in bib_entries:
            try:
                year = int(entry["fields"].get("year", "0"))
            except ValueError:
                year = 0
            if year < MIN_YEAR or year > MAX_YEAR:
                issues.append(
                    f"Reference {entry['key']} year {year} outside {MIN_YEAR}-{MAX_YEAR}."
                )

        cited_keys: set[str] = set()
        for path in sorted(SECTIONS_DIR.glob("*.tex")):
            for block in CITE_RE.findall(_read_text(path)):
                cited_keys.update(k.strip() for k in block.split(","))
        for block in CITE_RE.findall(prose):
            cited_keys.update(k.strip() for k in block.split(","))

        for old_key in OLD_TO_NEW:
            if old_key in cited_keys or old_key in bib_keys:
                issues.append(f"Stale pre-2021 citation key still present: {old_key}")
        for key in sorted(cited_keys - bib_keys):
            issues.append(f"Citation key not in references.bib: {key}")
        for key in sorted(bib_keys - cited_keys):
            issues.append(f"Uncited reference in bibliography: {key}")

    pass_lines: List[str] = []
    if not any("draft project name" in i for i in issues):
        pass_lines.append("PASS: no paperv2 references found.")
    if primary_audit and not any("30 days" in i or "real 30-day" in i for i in issues):
        pass_lines.append("PASS: dataset duration claim matches timestamp audit.")
    if not any("mislabels synthetic" in i for i in issues):
        pass_lines.append("PASS: synthetic/real dataset wording is consistent.")
    if not any("outside 2021-2026" in i or "Stale pre-2021" in i for i in issues):
        pass_lines.append("PASS: all references are from 2021-2026.")

    report_path = config.MANUSCRIPT_CONSISTENCY_REPORT
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Manuscript Consistency Report", "=" * 40, ""]
    if issues:
        lines.append("FAIL: Issues detected:")
        for item in issues:
            lines.append(f"  - {item}")
    else:
        lines.append("PASS: No major consistency problems detected.")
    for item in pass_lines:
        lines.append(item)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(issues) == 0
