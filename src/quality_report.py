# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Data-quality metrics (before vs after cleaning) -> metrics.json + markdown."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config
from src.cleaning import PLACEHOLDER_VALUES
from src.utils import to_markdown


def missing_table(raw: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """% missing per kept column: raw blanks, raw blanks + placeholders, cleaned."""
    rows = []
    for col in config.KEEP_COLUMNS:
        raw_col = raw[col]
        placeholder = raw_col.astype("string").str.strip().str.upper().isin(PLACEHOLDER_VALUES)
        # 'UNKNOWN' channel and 'Unspecified' status are real categories in the
        # source, not placeholders (cleaning keeps them), so don't count them.
        if col in ("open_data_channel_type", "status"):
            placeholder[:] = False
        rows.append({
            "column": col,
            "raw_missing_pct": round(100 * raw_col.isna().mean(), 2),
            "raw_missing_incl_placeholders_pct": round(100 * (raw_col.isna() | placeholder).mean(), 2),
            "clean_missing_pct": round(100 * clean_df[col].isna().mean(), 2),
        })
    return pd.DataFrame(rows)


def checks_to_dict(results) -> dict:
    """{check_name: {"failed": n, "pass_rate": x}} for JSON output."""
    return {r.name: {"failed": r.n_failed, "pass_rate": round(r.pass_rate, 4)} for r in results}


def build_metrics(raw, clean_df=None, rejected=None, counts=None, raw_results=None,
                  raw_rate=None, clean_results=None, clean_rate=None,
                  threshold=config.QUALITY_GATE_THRESHOLD, gate_passed=None) -> dict:
    """Collect every data-quality number into one dictionary.

    Works with partial information too: when the quality gate stops the run,
    only the raw-side numbers are filled in.
    """
    metrics = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "raw_files": sorted(raw["source_file"].unique().tolist()) if "source_file" in raw else [],
        "quality_gate": {"threshold": threshold,
                         "raw_row_pass_rate": None if raw_rate is None else round(raw_rate, 4),
                         "passed": gate_passed},
        "raw_checks": checks_to_dict(raw_results or []),
    }
    if clean_df is not None:
        created = clean_df["created_date"]
        closed = clean_df["closed_date"]
        metrics.update({
            "clean_rows": int(len(clean_df)),
            "clean_columns": int(clean_df.shape[1]),
            "rows_removed_total": int(len(raw) - len(clean_df)),
            "duplicate_keys_removed": counts["duplicate_keys"],
            "duplicate_submissions_removed": counts["duplicate_content"],
            "rows_rejected": counts["rows_rejected"],
            "rejected_by_reason": rejected["reject_reason"].value_counts().to_dict(),
            "clean_row_pass_rate": round(clean_rate, 4),
            "clean_checks": checks_to_dict(clean_results),
            "location_type_categories_raw": int(raw["location_type"].nunique()),
            "location_type_categories_clean": int(clean_df["location_type"].nunique()),
            "resolution_outliers_flagged_over_90_days": int(clean_df["is_resolution_outlier"].sum()),
            "requests_still_open": int(closed.isna().sum()),
            # Known issue we chose NOT to fix (see docs/assumptions.md):
            "closed_at_exact_midnight_pct": round(100 * (closed.dt.strftime("%H:%M:%S") == "00:00:00").mean(), 2),
            "created_at_exact_midnight_pct": round(100 * (created.dt.strftime("%H:%M:%S") == "00:00:00").mean(), 2),
        })
    return metrics


def write_metrics(metrics: dict, path: Path = config.METRICS_FILE) -> Path:
    """Write the metrics dictionary as pretty JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    return path


def write_report(metrics: dict, missing: pd.DataFrame, path: Path) -> Path:
    """Write a human-readable markdown data-quality report."""
    m = metrics
    checks = pd.DataFrame([
        {"stage": stage, "check": name, "rows_failed": v["failed"], "pass_rate": v["pass_rate"]}
        for stage, key in [("raw", "raw_checks"), ("cleaned", "clean_checks")]
        for name, v in m.get(key, {}).items()
    ])
    summary = pd.DataFrame([
        ("Raw rows", f"{m['raw_rows']:,}"),
        ("Cleaned rows", f"{m['clean_rows']:,}"),
        ("Duplicate unique_key removed", m["duplicate_keys_removed"]),
        ("Duplicate submissions removed (same second, type, descriptor, address)",
         m["duplicate_submissions_removed"]),
        ("Rows rejected (see data/cleaned/rejected_rows.csv)", m["rows_rejected"]),
        ("Rejected by reason", m["rejected_by_reason"]),
        ("Raw row-level validation pass rate", f"{m['quality_gate']['raw_row_pass_rate']:.2%}"),
        ("Quality-gate threshold", f"{m['quality_gate']['threshold']:.0%}"),
        ("Cleaned row-level validation pass rate", f"{m['clean_row_pass_rate']:.2%}"),
        ("location_type categories (raw -> clean)",
         f"{m['location_type_categories_raw']} -> {m['location_type_categories_clean']}"),
        ("Resolution-time outliers flagged (> 90 days, kept)", m["resolution_outliers_flagged_over_90_days"]),
        ("Requests still open (no closed_date)", m["requests_still_open"]),
        ("closed_date exactly 00:00:00 (not fixed)", f"{m['closed_at_exact_midnight_pct']}%"),
    ], columns=["metric", "value"])
    text = (
        "# Data-quality report\n\n"
        f"_Generated by `python -m src.run_part_a` at {m['run_timestamp_utc']}. "
        "Machine-readable copy: `outputs/reports/metrics.json`._\n\n"
        "## Summary\n\n" + to_markdown(summary) + "\n\n"
        "## Validation checks (row level)\n\n" + to_markdown(checks) + "\n\n"
        "## Missing values before and after cleaning (% of rows)\n\n"
        "Missing % can go UP after cleaning: placeholders such as 'Unspecified' or "
        "'N/A' are turned into real missing values, and invalid ZIPs/coordinates are "
        "set to missing instead of being kept as wrong values.\n\n"
        + to_markdown(missing) + "\n"
    )
    path.write_text(text, encoding="utf-8")
    return path
