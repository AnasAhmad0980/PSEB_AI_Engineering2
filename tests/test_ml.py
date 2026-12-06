# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Unit tests for Part B split, pipeline fitting and predict.py CLI."""

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import features, predict, run_part_b
from tests.test_cleaning import make_raw


def test_temporal_split_respects_cutoff_and_never_mixes_dates():
    df = pd.DataFrame({
        "created_date": [
            "2023-01-09T10:00:00.000",
            "2023-07-07T23:59:59.000",
            "2023-08-17T00:00:01.000",
            "2023-10-03T12:00:00.000",
        ],
        "x": [1, 2, 3, 4],
    })
    train_df, test_df = run_part_b.temporal_split(df, split_date="2023-08-01")
    assert train_df["x"].tolist() == [1, 2]
    assert test_df["x"].tolist() == [3, 4]


def test_predict_cli_scores_valid_csv_and_rejects_bad_csv(tmp_path):
    raw_train = pd.concat([make_raw()] * 12, ignore_index=True)
    X_train = features.select_feature_inputs(raw_train)
    y_train = pd.Series([1, 0, 1] * 12)

    pipe = features.build_full_pipeline(
        LogisticRegression(solver="saga", max_iter=1000, C=0.5),
        min_category_freq=2,
    )
    pipe.fit(X_train, y_train)
    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)

    in_csv = tmp_path / "new.csv"
    out_csv = tmp_path / "preds.csv"
    make_raw().drop(columns=["closed_date", "status"]).to_csv(in_csv, index=False)

    rc = predict.main([str(in_csv), "--output", str(out_csv), "--model", str(model_path)])
    assert rc == 0 and out_csv.exists()
    scored = pd.read_csv(out_csv)
    assert len(scored) == 3
    assert {"prob_closed_within_24h", "predicted_closed_within_24h"} <= set(scored.columns)

    # Missing required columns -> fails cleanly with non-zero exit code
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"agency": ["NYPD"]}).to_csv(bad_csv, index=False)
    rc_bad = predict.main([str(bad_csv), "--output", str(out_csv), "--model", str(model_path)])
    assert rc_bad == 1

    # Missing file -> exit code 2
    assert predict.main([str(tmp_path / "nope.csv"), "--model", str(model_path)]) == 2


def test_score_dataframe_raises_when_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Saved pipeline not found"):
        predict.score_dataframe(make_raw(), model_path=tmp_path / "missing.joblib")
