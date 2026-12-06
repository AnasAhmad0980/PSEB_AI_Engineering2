# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Part A pipeline: load -> validate raw -> quality gate -> clean -> validate
clean -> save -> summaries -> charts -> SQLite -> data-quality report.

Usage:
    python -m src.run_part_a                       # normal run on data/raw
    python -m src.run_part_a --raw-dir data/tmp/corrupted \
        --metrics-file outputs/reports/metrics_corrupted.json   # gate demo

Exit code 0 = success, 1 = quality gate / validation failed, 2 = missing input.
"""

import argparse
import sys
from pathlib import Path

from src import analysis, config, sql_analysis, visualize
from src.cleaning import clean
from src.load import load_raw
from src.quality_report import build_metrics, missing_table, write_metrics, write_report
from src.validation import (DataValidationError, QualityGateError, quality_gate, raw_rules,
                            summarize, validate_clean)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the Part A data-quality pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR,
                        help="folder with nyc311_*.csv.gz raw files")
    parser.add_argument("--threshold", type=float, default=config.QUALITY_GATE_THRESHOLD,
                        help="minimum raw row pass rate (0-1) before the pipeline stops")
    parser.add_argument("--metrics-file", type=Path, default=config.METRICS_FILE,
                        help="where to write metrics.json")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # 1. Load (raw files are only read, never written)
    try:
        raw = load_raw(args.raw_dir)
    except FileNotFoundError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    print(f"[1/7] Loaded {len(raw):,} raw rows from {args.raw_dir}")

    # 2. Validate raw data and apply the quality gate
    raw_results, raw_rate = summarize(raw_rules(raw))
    print(f"[2/7] Raw row-level pass rate: {raw_rate:.2%} (threshold {args.threshold:.0%})")
    try:
        quality_gate(raw_rate, args.threshold)
    except QualityGateError as err:
        write_metrics(build_metrics(raw, raw_results=raw_results, raw_rate=raw_rate,
                                    threshold=args.threshold, gate_passed=False), args.metrics_file)
        for r in raw_results:
            if r.n_failed:
                print(f"       - {r.name}: {r.n_failed:,} rows failed", file=sys.stderr)
        print(f"\n{err}\nMetrics written to {args.metrics_file}", file=sys.stderr)
        return 1

    # 3. Clean + 4. validate the cleaned table (raises loudly if cleaning is wrong)
    clean_df, rejected, counts = clean(raw)
    try:
        clean_results, clean_rate = validate_clean(clean_df)
    except DataValidationError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"[3/7] Cleaned: {len(clean_df):,} rows kept, {counts['rows_rejected']} rejected, "
          f"{counts['duplicate_keys'] + counts['duplicate_content']} duplicates removed")

    # 5. Save cleaned data to a SEPARATE folder
    config.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(config.CLEAN_FILE, index=False)
    rejected.to_csv(config.REJECTED_FILE, index=False)
    print(f"[4/7] Saved {config.CLEAN_FILE.relative_to(config.ROOT)} and rejected rows")

    # 6. Pandas / NumPy summaries
    enriched = analysis.add_analysis_columns(clean_df)
    tables = analysis.run_all(enriched)
    print(f"[5/7] Saved {len(tables)} summary tables to outputs/reports/")

    # 7. SQLite queries
    sql_results = sql_analysis.run_all(clean_df)
    print(f"[6/7] Ran {len(sql_results)} SQL queries -> outputs/reports/sql_results.md")

    # 8. Charts + data-quality report
    missing = missing_table(raw, clean_df)
    missing.to_csv(config.REPORT_DIR / "missing_before_after.csv", index=False)
    visualize.plot_median_resolution_by_agency(tables["summary_by_agency"])
    visualize.plot_resolution_distribution(enriched)
    visualize.plot_hourly_volume(tables["hourly_volume_by_channel"])
    visualize.plot_missing_before_after(missing)
    visualize.plot_requests_per_10k(sql_results["q1_requests_per_10k_by_borough"])
    captions = "\n".join(f"- **{k}.png**: {v}" for k, v in visualize.CAPTIONS.items())
    (config.FIG_DIR / "captions.md").write_text("# Figure captions\n\n" + captions + "\n", encoding="utf-8")

    metrics = build_metrics(raw, clean_df, rejected, counts, raw_results, raw_rate,
                            clean_results, clean_rate, args.threshold, gate_passed=True)
    write_metrics(metrics, args.metrics_file)
    write_report(metrics, missing, config.REPORT_DIR / "data_quality_report.md")
    print(f"[7/7] Saved {len(visualize.CAPTIONS)} figures, metrics.json and data_quality_report.md")
    print("Part A finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
