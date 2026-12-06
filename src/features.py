# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Feature definitions, leakage guard and scikit-learn preprocessing pipeline.

Putting row-level feature extraction inside a scikit-learn transformer means
the saved Pipeline object accepts raw request columns directly (both during
training in Part B and when scoring new CSV files in predict.py) without any
train/test leakage.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src import config
from src.analysis import haversine_km
from src.cleaning import (
    PLACEHOLDER_VALUES,
    clean_zip,
    normalize_text,
    replace_placeholders,
    standardize_location_type,
)

# Raw columns that MUST exist at prediction time (all known when a 311 ticket
# is first created).
REQUIRED_INPUT_COLUMNS = [
    "created_date",
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "address_type",
    "city",
    "community_board",
    "borough",
    "open_data_channel_type",
    "latitude",
    "longitude",
]

# Columns that reveal post-creation outcome or act as non-generalisable IDs.
# Kept in an explicit list so tests and training code can assert none leak in.
LEAKAGE_COLUMNS = [
    "closed_date",
    "resolution_hours",
    "is_resolution_outlier",
    "status",
    "resolution_description",
    "resolution_action_updated_date",
    "due_date",
    "unique_key",
    "source_file",
]

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "distance_to_city_hall_km",
    "created_hour",
    "day_of_week",
    "is_weekend",
    "hour_sin",
    "hour_cos",
]

CATEGORICAL_FEATURES = [
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "address_type",
    "borough",
    "open_data_channel_type",
    "community_board",
    "city",
    "incident_zip",
]


def make_target(df: pd.DataFrame) -> pd.Series:
    """Build binary target ``closed_within_24h`` from ``resolution_hours``.

    Requests with missing ``resolution_hours`` are open tickets from 2023 that
    still had not closed when the data was pulled (>3 years later), so they did
    not close within 24 hours and receive label 0. Keeping them avoids
    survivorship bias against agencies with long-running open cases.
    """
    hours = pd.to_numeric(df["resolution_hours"], errors="coerce")
    closed_fast = (hours >= 0) & (hours <= config.TARGET_HOURS)
    return closed_fast.astype(int).rename(config.TARGET)


def validate_input_columns(df: pd.DataFrame) -> None:
    """Fail loudly if ``df`` is empty or missing required input columns."""
    if df.empty:
        raise ValueError("Input table has 0 rows; nothing to score.")
    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input table is missing required columns: {missing}")


def select_feature_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Return ONLY the allowed creation-time columns, dropping any leakage."""
    validate_input_columns(df)
    out = df[REQUIRED_INPUT_COLUMNS].copy()
    leaked = set(out.columns) & set(LEAKAGE_COLUMNS)
    if leaked:
        raise AssertionError(f"Leakage columns slipped into X: {sorted(leaked)}")
    return out


class RequestFeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless row-wise transformer turning raw 311 columns into ML features.

    Because ``fit`` stores no statistics from the data, there is zero risk of
    target or distribution leakage; statistical steps (median imputation,
    scaling, infrequent-category grouping) happen downstream in
    ``ColumnTransformer``, fitted strictly on training folds.
    """

    def fit(self, X: pd.DataFrame, y=None):
        validate_input_columns(X)
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_input_columns(X)
        out = pd.DataFrame(index=X.index)

        # 1. Time features from created_date (hour + weekday; we intentionally
        # omit raw month so models trained on Jan-Jul do not linearly
        # extrapolate onto Oct/Dec future dates).
        created = pd.to_datetime(X["created_date"], errors="coerce", format="ISO8601")
        hour = created.dt.hour.astype(float)
        dow = created.dt.dayofweek.astype(float)
        out["created_hour"] = hour
        out["day_of_week"] = dow
        out["is_weekend"] = np.where(dow.isna(), np.nan, (dow >= 5).astype(float))
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

        # 2. Spatial features (coordinates outside NYC -> NaN -> median-imputed later)
        lat = pd.to_numeric(X["latitude"], errors="coerce").to_numpy(dtype=float)
        lon = pd.to_numeric(X["longitude"], errors="coerce").to_numpy(dtype=float)
        inside = (
            (lat >= config.NYC_LAT_RANGE[0]) & (lat <= config.NYC_LAT_RANGE[1])
            & (lon >= config.NYC_LON_RANGE[0]) & (lon <= config.NYC_LON_RANGE[1])
        )
        clean_lat = np.where(inside, lat, np.nan)
        clean_lon = np.where(inside, lon, np.nan)
        out["latitude"] = clean_lat
        out["longitude"] = clean_lon
        out["distance_to_city_hall_km"] = haversine_km(clean_lat, clean_lon)

        # 3. Standardised categoricals (handles raw unseen CSVs identically).
        # Convert pd.NA -> np.nan in object dtype for scikit-learn SimpleImputer.
        for col in ["agency", "complaint_type", "descriptor", "address_type",
                    "borough", "community_board", "city"]:
            cleaned = normalize_text(replace_placeholders(X[col], PLACEHOLDER_VALUES))
            out[col] = _to_object_nan(cleaned)

        channel = normalize_text(replace_placeholders(X["open_data_channel_type"], PLACEHOLDER_VALUES))
        out["open_data_channel_type"] = _to_object_nan(channel.fillna("UNKNOWN"))
        loc = standardize_location_type(replace_placeholders(X["location_type"], PLACEHOLDER_VALUES))
        out["location_type"] = _to_object_nan(loc)
        out["incident_zip"] = _to_object_nan(clean_zip(X["incident_zip"]))

        return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def _to_object_nan(series: pd.Series) -> pd.Series:
    """Return an object-dtype Series where missing values are strictly np.nan."""
    arr = np.where(series.isna(), np.nan, series.astype(object))
    return pd.Series(arr, index=series.index, dtype=object)


def build_preprocessor(min_category_freq: int = 25, sparse_output: bool = True) -> ColumnTransformer:
    """Build the leakage-free ColumnTransformer (imputation + scaling + OHE)."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_category_freq,
            sparse_output=sparse_output,
        )),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_ordinal_preprocessor(max_categories: int = 254) -> ColumnTransformer:
    """Preprocessor for HistGradientBoosting native categorical splits (<=255 bins)."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            max_categories=max_categories,
        )),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_full_pipeline(estimator, min_category_freq: int = 25,
                        ordinal_categories: bool = False) -> Pipeline:
    """Bundle feature extraction, preprocessing and estimator in ONE Pipeline."""
    pre = (
        build_ordinal_preprocessor()
        if ordinal_categories
        else build_preprocessor(min_category_freq=min_category_freq)
    )
    return Pipeline([
        ("features", RequestFeatureBuilder()),
        ("preprocess", pre),
        ("model", estimator),
    ])
