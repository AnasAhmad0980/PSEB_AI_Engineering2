# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Score unseen 311 requests using the saved Part B pipeline (predict.py).

Feature-importance note (from permutation importance on the held-out test set):
`agency`, `complaint_type` and `descriptor` matter most because NYPD patrol
complaints (noise, illegal parking) close in under an hour, whereas HPD
housing inspections, DPR tree work and TLC complaints require scheduled field
visits or hearings that take days to months.

Usage:
    python -m src.predict data/new/unseen_requests.csv
    python src/predict.py data/new/unseen_requests.csv --output outputs/reports/unseen_predictions.csv
    python -m src.predict data/new/unseen_requests.csv --labels data/new/unseen_labels.csv
"""

import argparse
import sys
from pathlib import Path

# Allow running directly as `python src/predict.py ...` as well as `-m src.predict`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, features, ml_evaluate  # noqa: E402

DEFAULT_OUTPUT = config.REPORT_DIR / "unseen_predictions.csv"


def score_dataframe(df: pd.DataFrame, model_path: Path = config.MODEL_FILE,
                    threshold: float = 0.5) -> pd.DataFrame:
    """Validate input columns, load the saved pipeline and return predictions."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Saved pipeline not found at {model_path}. Run `python -m src.run_part_b` first."
        )
    X = features.select_feature_inputs(df)
    pipeline = joblib.load(model_path)
    probs = pipeline.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    keep_id = ["unique_key"] if "unique_key" in df.columns else []
    summary_cols = keep_id + ["created_date", "agency", "complaint_type", "borough",
                              "open_data_channel_type"]
    out = df[[c for c in summary_cols if c in df.columns]].copy()
    out["prob_closed_within_24h"] = np.round(probs, 4)
    out["predicted_closed_within_24h"] = preds
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score new 311 rows with the saved ML pipeline.")
    parser.add_argument("input_csv", type=Path, help="CSV file of new 311 requests to score")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT,
                        help=f"where to save predictions CSV (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--model", type=Path, default=config.MODEL_FILE,
                        help="path to saved joblib pipeline")
    parser.add_argument("--labels", type=Path, default=None,
                        help="optional labels CSV (e.g. data/new/unseen_labels.csv) to check accuracy")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.input_csv.exists():
        print(f"ERROR: Input CSV not found: {args.input_csv}", file=sys.stderr)
        return 2

    try:
        raw_new = pd.read_csv(args.input_csv, dtype=str)
        scored = score_dataframe(raw_new, model_path=args.model)
    except (FileNotFoundError, ValueError, KeyError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    pos_share = scored["predicted_closed_within_24h"].mean()
    print(f"Scored {len(scored):,} unseen rows -> {args.output} "
          f"({pos_share:.1%} predicted to close within 24h)")

    if args.labels is not None and args.labels.exists():
        labels = pd.read_csv(args.labels, dtype=str)
        merged = scored.merge(
            labels[["unique_key", "created_date", "closed_date"]],
            on="unique_key", suffixes=("", "_lbl"),
        )
        c_dt = pd.to_datetime(merged["created_date_lbl"], errors="coerce", format="ISO8601")
        cl_dt = pd.to_datetime(merged["closed_date"], errors="coerce", format="ISO8601")
        hours = (cl_dt - c_dt).dt.total_seconds() / 3600.0
        y_true = ((hours >= 0) & (hours <= config.TARGET_HOURS)).astype(int)
        metrics = ml_evaluate.compute_metrics(y_true, merged["prob_closed_within_24h"])
        print(f"Unseen-day evaluation (n={len(merged)}): "
              f"ROC-AUC={metrics['roc_auc']:.4f}, F1={metrics['f1']:.4f}, "
              f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
