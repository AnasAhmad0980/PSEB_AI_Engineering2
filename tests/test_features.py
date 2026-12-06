# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Unit tests for src/features.py (leakage guard, column validation, pipeline)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src import features as f
from tests.test_cleaning import make_raw


def test_make_target_handles_open_and_fast_rows():
    df = pd.DataFrame({"resolution_hours": [0.5, 24.0, 24.1, np.nan]})
    target = f.make_target(df)
    # 0.5h and 24.0h -> 1; 24.1h and still-open NaN -> 0
    assert target.tolist() == [1, 1, 0, 0]


def test_select_feature_inputs_strips_leakage_columns():
    raw = make_raw()
    raw["resolution_hours"] = [2.0, 72.0, np.nan]
    raw["is_resolution_outlier"] = [False, False, False]
    X = f.select_feature_inputs(raw)
    assert set(X.columns) == set(f.REQUIRED_INPUT_COLUMNS)
    assert set(X.columns).isdisjoint(f.LEAKAGE_COLUMNS)


def test_validate_input_columns_fails_on_missing_or_empty():
    with pytest.raises(ValueError, match="0 rows"):
        f.validate_input_columns(pd.DataFrame())
    with pytest.raises(ValueError, match="missing required columns"):
        f.validate_input_columns(pd.DataFrame({"agency": ["NYPD"]}))


def test_request_feature_builder_extracts_time_and_spatial_features():
    X = f.select_feature_inputs(make_raw())
    builder = f.RequestFeatureBuilder().fit(X)
    transformed = builder.transform(X)
    assert list(transformed.columns) == f.NUMERIC_FEATURES + f.CATEGORICAL_FEATURES
    assert transformed["created_hour"].tolist() == [10.0, 11.0, 12.0]
    # Row 3 had lat=0, lon=0 (outside NYC) -> cleaned to NaN
    assert np.isnan(transformed["latitude"].iloc[2])
    assert transformed["location_type"].iloc[0] == "STREET/SIDEWALK"


def test_full_pipeline_handles_unseen_categories_at_inference():
    X_train = pd.concat([f.select_feature_inputs(make_raw())] * 10, ignore_index=True)
    y_train = pd.Series([1, 0, 0] * 10)
    pipe = f.build_full_pipeline(DummyClassifier(strategy="most_frequent"), min_category_freq=2)
    pipe.fit(X_train, y_train)

    X_new = f.select_feature_inputs(make_raw(
        complaint_type=["BRAND NEW COMPLAINT", "ANOTHER UNSEEN TYPE", "THIRD NEW TYPE"],
        incident_zip=["99999", "ABCDE", "10001"],
    ))
    preds = pipe.predict(X_new)
    assert len(preds) == 3
