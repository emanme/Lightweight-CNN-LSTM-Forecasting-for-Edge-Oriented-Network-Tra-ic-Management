"""Audit bibliography years and emit reference replacement report."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple

from . import config
from .utils import log_info, write_text_log

BIB_PATH = config.PROJECT_ROOT / "paper" / "references.bib"
SECTIONS_DIR = config.PROJECT_ROOT / "paper" / "sections"
MAIN_TEX = config.PROJECT_ROOT / "paper" / "main.tex"

AUDIT_CSV = config.TABLES_DIR / "reference_audit.csv"
AUDIT_REPORT = config.LOGS_DIR / "reference_audit_report.txt"

MIN_YEAR = 2021
MAX_YEAR = 2026

ENTRY_RE = re.compile(
    r"@(?P<type>\w+)\s*\{\s*(?P<key>[^,]+),"
    r"(?P<body>.*?)(?=\n@|\Z)",
    re.DOTALL,
)
FIELD_RE = re.compile(r"(\w+)\s*=\s*[{\"](.*?)[}\"]\s*,?", re.DOTALL)
CITE_RE = re.compile(r"\\cite\{([^}]+)\}")

OLD_TO_NEW: Dict[str, str] = {
    "shi2016edge": "singh2023edgeai",
    "mao2017survey": "chang2021aiot",
    "satyanarayanan2017emergence": "singh2023edgeai",
    "wang2018resource": "lykakis2025traffic5g",
    "jacobson1989congestion": "lykakis2025traffic5g",
    "box2015time": "ferreira2023traffic",
    "hochreiter1997lstm": "huang2022convlstm",
    "kim2019energy": "huang2022convlstm",
    "lecun1998gradient": "zhang2025cnnlstmgru",
    "vaswani2017attention": "nie2023patchtst",
    "zhang2019deep": "wang2024cellular",
    "ahmed2010network": "makridakis2022m5",
    "hyndman2006another": "kolassa2026smape",
    "hoerl1970ridge": "ferreira2023traffic",
    "breiman2001random": "makridakis2022m5",
    "pedregosa2011sklearn": "sklearn2025",
    "abadi2016tensorflow": "litert2025",
    "kingma2015adam": "capogrosso2024tinyml",
    "lakhina2004characteristics": "meghdouri2022observers",
    "goodfellow2016deep": "capogrosso2024tinyml",
    "diebold1995comparing": "makridakis2022m5",
    "lecun2015deep": "capogrosso2024tinyml",
    "li2020federated": "chang2021aiot",
}

KEY_CATEGORY: Dict[str, str] = {
    "singh2023edgeai": "Edge computing / Edge AI",
    "chang2021aiot": "Edge computing / Edge AI",
    "ferreira2023traffic": "Network traffic forecasting",
    "wang2024dlntp": "Network traffic forecasting",
    "lykakis2025traffic5g": "Network traffic forecasting",
    "wang2024cellular": "Network traffic forecasting",
    "huang2022convlstm": "CNN-LSTM / deep sequence models",
    "zhang2025cnnlstmgru": "CNN-LSTM / deep sequence models",
    "zhou2021informer": "Transformer forecasting",
    "nie2023patchtst": "Transformer forecasting",
    "capogrosso2024tinyml": "TFLite / TinyML / deployment",
    "litert2025": "TFLite / TinyML / deployment",
    "makridakis2022m5": "Forecast metrics / evaluation",
    "kolassa2026smape": "Forecast metrics / evaluation",
    "meghdouri2022observers": "PCAP / flow features",
    "sarhan2022featuresets": "PCAP / flow features",
    "tcpdump2024": "PCAP tooling",
    "sklearn2025": "Software documentation",
}


def _parse_bib(path: Path) -> List[Dict]:
    text = path.read_text(encoding="utf-8")
    entries = []
    for match in ENTRY_RE.finditer(text):
        fields = {
            m.group(1).lower(): m.group(2).strip()
            for m in FIELD_RE.finditer(match.group("body"))
        }
        entries.append(
            {
                "type": match.group("type").lower(),
                "key": match.group("key").strip(),
                "fields": fields,
            }
        )
    return entries


def _first_author(fields: Dict) -> str:
    author = fields.get("author", "")
    if " and " in author:
        author = author.split(" and ")[0]
    if "," in author:
        return author.split(",")[0].strip()
    return author.split()[0].strip() if author else ""


def _venue(fields: Dict) -> str:
    for key in ("journal", "booktitle", "school", "howpublished"):
        if key in fields:
            return fields[key].replace("\\url{", "").replace("}", "")[:120]
    return ""


def _doi_or_url(fields: Dict) -> str:
    return fields.get("doi", fields.get("url", ""))


def _collect_cite_keys() -> set[str]:
    keys: set[str] = set()
    paths = [MAIN_TEX, *sorted(SECTIONS_DIR.glob("*.tex"))]
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for block in CITE_RE.findall(text):
            for key in block.split(","):
                keys.add(key.strip())
    return keys


def run_reference_audit() -> Tuple[bool, List[Dict]]:
    """Audit references.bib; return (pass, rows)."""
    if not BIB_PATH.exists():
        raise FileNotFoundError(f"Missing bibliography: {BIB_PATH}")

    entries = _parse_bib(BIB_PATH)
    cited_keys = _collect_cite_keys()
    bib_keys = {e["key"] for e in entries}

    rows: List[Dict] = []
    issues: List[str] = []
    old_keys_present = []

    for idx, entry in enumerate(entries, start=1):
        fields = entry["fields"]
        year_raw = fields.get("year", "")
        try:
            year = int(year_raw)
        except ValueError:
            year = -1
            issues.append(f"Invalid year for {entry['key']}: {year_raw}")

        within = MIN_YEAR <= year <= MAX_YEAR
        if not within:
            issues.append(f"Reference {entry['key']} year {year} outside {MIN_YEAR}-{MAX_YEAR}.")

        replacement = ""
        for old_key, new_key in OLD_TO_NEW.items():
            if new_key == entry["key"]:
                replacement = old_key
                break

        rows.append(
            {
                "Reference number": idx,
                "Key": entry["key"],
                "First author": _first_author(fields),
                "Year": year,
                "Title": fields.get("title", "").replace("{", "").replace("}", ""),
                "Venue": _venue(fields),
                "Category": KEY_CATEGORY.get(entry["key"], "General"),
                "Is within 2021-2026?": "YES" if within else "NO",
                "Replacement for old reference": replacement,
                "DOI/URL": _doi_or_url(fields),
            }
        )

    for old_key in OLD_TO_NEW:
        if old_key in bib_keys:
            old_keys_present.append(old_key)
            issues.append(f"Old reference key still in bib: {old_key}")

    missing_in_bib = sorted(cited_keys - bib_keys)
    uncited = sorted(bib_keys - cited_keys)

    if missing_in_bib:
        issues.append(f"Citations missing from bib: {', '.join(missing_in_bib)}")
    if uncited:
        issues.append(f"Uncited bib entries: {', '.join(uncited)}")

    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    lines = ["Reference Audit Report", "=" * 40, ""]
    if issues:
        lines.append("Issues:")
        for item in issues:
            lines.append(f"  - {item}")
        lines.append("")
        lines.append("FAIL: References older than 2021 remain.")
    else:
        lines.append("PASS: All references are from 2021-2026.")

    lines.append(f"Total references: {len(entries)}")
    lines.append(f"Cited keys: {len(cited_keys)}")
    if old_keys_present:
        lines.append(f"Stale old keys in bib: {', '.join(old_keys_present)}")

    write_text_log(AUDIT_REPORT, "\n".join(lines))
    log_info(f"Reference audit saved to {AUDIT_CSV}")
    return len(issues) == 0, rows
