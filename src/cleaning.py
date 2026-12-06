# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Cleaning functions for the NYC 311 data.

Every function takes a DataFrame/Series and returns a NEW object (the input is
never modified in place), so each step can be tested on its own and the raw
data in memory stays untouched.
"""

import re

import numpy as np
import pandas as pd

from src import config

# Messy spellings of the same location type, mapped to one label.
# Keys are compared after upper-casing and trimming.
LOCATION_TYPE_MAP = {
    "STREET/SIDEWALK": "STREET/SIDEWALK",
    "STREET": "STREET/SIDEWALK",
    "SIDEWALK": "STREET/SIDEWALK",
    "STREET/CURBSIDE": "STREET/SIDEWALK",
    "RESIDENTIAL BUILDING": "RESIDENTIAL BUILDING",
    "RESIDENTIAL BUILDING/HOUSE": "RESIDENTIAL BUILDING",
    "RESIDENTIAL": "RESIDENTIAL BUILDING",
    "3+ FAMILY APT. BUILDING": "RESIDENTIAL BUILDING",
    "3+ FAMILY APARTMENT BUILDING": "RESIDENTIAL BUILDING",
    "1-2 FAMILY DWELLING": "RESIDENTIAL BUILDING",
    "1-2 FAMILY MIXED USE BUILDING": "RESIDENTIAL BUILDING",
    "3+ FAMILY MIXED USE BUILDING": "RESIDENTIAL BUILDING",
    "PRIVATE HOUSE": "RESIDENTIAL BUILDING",
    "APARTMENT": "RESIDENTIAL BUILDING",
    "STORE/COMMERCIAL": "COMMERCIAL",
    "COMMERCIAL BUILDING": "COMMERCIAL",
    "COMERCIAL": "COMMERCIAL",  # typo found in the raw data
    "COMMERCIAL": "COMMERCIAL",
    "CLUB/BAR/RESTAURANT": "COMMERCIAL",
    "RESTAURANT/BAR/DELI/BAKERY": "COMMERCIAL",
    "BUSINESS": "COMMERCIAL",
    "RESTAURANT": "COMMERCIAL",
    "PARK": "PARK",
    "PARK/PLAYGROUND": "PARK",
}

# Values that mean "we don't know" in the raw file. We turn them into real NaN
# so missing-value counts are honest.
PLACEHOLDER_VALUES = {"UNSPECIFIED", "N/A", "NA", "NONE", "NULL", "UNKNOWN", ""}


def select_columns(df: pd.DataFrame, keep=config.KEEP_COLUMNS) -> pd.DataFrame:
    """Return only the columns listed in ``keep`` (in that order).

    Raises:
        KeyError: if a required column is missing from ``df`` - better to fail
            loudly than to silently produce a half-empty table.
    """
    missing = [col for col in keep if col not in df.columns]
    if missing:
        raise KeyError(f"Raw data is missing required columns: {missing}")
    return df[list(keep)].copy()


def normalize_text(series: pd.Series) -> pd.Series:
    """Trim, collapse repeated spaces and upper-case a text column.

    ``"  west  195 street "`` -> ``"WEST 195 STREET"``. Missing values stay NaN.
    """
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.upper()
        .astype(object)
        .where(series.notna(), np.nan)
    )


def replace_placeholders(series: pd.Series, placeholders=PLACEHOLDER_VALUES) -> pd.Series:
    """Turn placeholder strings such as 'Unspecified' or 'N/A' into NaN.

    The comparison is case-insensitive and ignores surrounding spaces.
    """
    upper = series.astype("string").str.strip().str.upper()
    return series.where(~upper.isin(placeholders), np.nan)


def parse_dates(df: pd.DataFrame, columns=config.DATE_COLUMNS) -> pd.DataFrame:
    """Convert the given text columns to pandas datetimes.

    Unparseable values become ``NaT`` instead of crashing; the validation step
    counts them afterwards.
    """
    out = df.copy()
    for col in columns:
        out[col] = pd.to_datetime(out[col], errors="coerce", format="ISO8601")
    return out


def clean_zip(series: pd.Series) -> pd.Series:
    """Standardise ZIP codes to 5-digit strings; invalid ones become NaN.

    * ``"11205-1234"`` (ZIP+4) -> ``"11205"``
    * ``"11205.0"`` (read as float somewhere upstream) -> ``"11205"``
    * outside the NYC range 10000-11697, letters, ``"00000"`` -> NaN
    """
    text = series.astype("string").str.strip()
    five = text.str.extract(r"^(\d{5})(?:-\d{4}|\.0)?$", expand=False)
    as_number = pd.to_numeric(five, errors="coerce")
    low, high = config.NYC_ZIP_RANGE
    valid = as_number.between(low, high)
    return five.where(valid, np.nan).astype(object)


def standardize_location_type(series: pd.Series, mapping=LOCATION_TYPE_MAP) -> pd.Series:
    """Merge different spellings of the same place into one category.

    Known spellings are mapped (e.g. 'Street', 'Sidewalk' -> 'STREET/SIDEWALK');
    any other non-missing value is kept upper-cased, so no information is lost.
    """
    upper = normalize_text(series)
    mapped = upper.map(mapping)
    return mapped.fillna(upper)


def clean_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert latitude/longitude to floats; points outside NYC become NaN.

    Uses NumPy boolean masks (vectorised - no Python loop over rows).
    """
    out = df.copy()
    lat = pd.to_numeric(out["latitude"], errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(out["longitude"], errors="coerce").to_numpy(dtype=float)
    inside = (
        (lat >= config.NYC_LAT_RANGE[0]) & (lat <= config.NYC_LAT_RANGE[1])
        & (lon >= config.NYC_LON_RANGE[0]) & (lon <= config.NYC_LON_RANGE[1])
    )
    out["latitude"] = np.where(inside, lat, np.nan)
    out["longitude"] = np.where(inside, lon, np.nan)
    return out


def standardize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Apply text normalisation and placeholder handling to categorical columns."""
    out = df.copy()
    for col in ["agency", "complaint_type", "descriptor", "address_type", "city",
                "borough", "open_data_channel_type", "community_board"]:
        out[col] = normalize_text(replace_placeholders(out[col]))
    # 'UNKNOWN' channel is a real category in the source (request came through
    # an unknown channel) - we turned it into NaN above, so restore it as a label.
    out["open_data_channel_type"] = out["open_data_channel_type"].fillna("UNKNOWN")
    out["location_type"] = standardize_location_type(replace_placeholders(out["location_type"]))
    out["incident_zip"] = clean_zip(out["incident_zip"])
    # Status keeps its original casing because the allowed values use it.
    out["status"] = out["status"].astype("string").str.strip().astype(object)
    return out


def remove_duplicates(df: pd.DataFrame, subset=None):
    """Drop duplicate rows and report how many were removed.

    Two kinds of duplicate are removed:
    1. the same ``unique_key`` appearing twice (a true duplicate record);
    2. the same complaint filed for the same address and descriptor at the
       exact same second (a double submission). ``subset`` controls this key.

    Returns:
        (clean_df, counts) where counts = {"duplicate_keys": int,
        "duplicate_content": int}.
    """
    if subset is None:
        subset = ["created_date", "complaint_type", "descriptor", "incident_address_key"]
    out = df.drop_duplicates(subset=["unique_key"], keep="first")
    n_key = len(df) - len(out)
    present = [col for col in subset if col in out.columns]
    before = len(out)
    out = out.drop_duplicates(subset=present, keep="first")
    n_content = before - len(out)
    return out.reset_index(drop=True), {"duplicate_keys": n_key, "duplicate_content": n_content}


def add_resolution_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``resolution_hours`` = closed_date - created_date, in hours.

    Negative durations (closed before it was created) are impossible, so they
    are set to NaN and flagged in ``invalid_close_time`` for the rejection step.
    Also adds ``is_resolution_outlier`` for durations above config.OUTLIER_HOURS.
    """
    out = df.copy()
    hours = (out["closed_date"] - out["created_date"]).dt.total_seconds().to_numpy() / 3600
    out["invalid_close_time"] = hours < 0
    out["resolution_hours"] = np.where(hours < 0, np.nan, hours)
    out["is_resolution_outlier"] = out["resolution_hours"] > config.OUTLIER_HOURS
    return out


def split_rejected(df: pd.DataFrame):
    """Separate rows that cannot be trusted at all from the usable rows.

    A row is rejected (and written to rejected_rows.csv with a reason) when:
    * ``created_date`` could not be parsed - we cannot place it in time;
    * it was closed before it was created (``invalid_close_time``);
    * its status is 'Closed' but it has no closed date.

    Returns:
        (kept_df, rejected_df) - rejected_df has an extra ``reject_reason``.
    """
    reasons = pd.Series("", index=df.index, dtype=object)
    reasons[df["created_date"].isna()] += "missing_created_date;"
    reasons[df["invalid_close_time"]] += "closed_before_created;"
    closed_no_date = (df["status"] == "Closed") & df["closed_date"].isna()
    reasons[closed_no_date] += "closed_without_closed_date;"
    bad = reasons != ""
    rejected = df[bad].copy()
    rejected["reject_reason"] = reasons[bad].str.rstrip(";")
    return df[~bad].reset_index(drop=True), rejected.reset_index(drop=True)


def clean(raw: pd.DataFrame):
    """Run the full cleaning sequence on the raw 311 table.

    Order matters: parse types first, standardise text, then de-duplicate
    (so 'Brooklyn ' and 'BROOKLYN' count as the same), then derive the
    resolution time and reject impossible rows.

    Returns:
        (clean_df, rejected_df, counts) - counts holds the numbers used in the
        data-quality report.
    """
    df = select_columns(raw, config.KEEP_COLUMNS + ["incident_address"])
    df = parse_dates(df)
    df = standardize_categories(df)
    df = clean_coordinates(df)
    # Normalised address used only as part of the duplicate key.
    df["incident_address_key"] = normalize_text(df["incident_address"])
    df, dup_counts = remove_duplicates(df)
    df = df.drop(columns=["incident_address", "incident_address_key"])
    df = add_resolution_hours(df)
    df, rejected = split_rejected(df)
    df = df.drop(columns=["invalid_close_time"])
    df["unique_key"] = df["unique_key"].astype("int64")
    counts = {**dup_counts, "rows_rejected": len(rejected)}
    return df, rejected, counts


def slugify(text: str) -> str:
    """Make a safe lower-case file/column name: 'Noise - Street' -> 'noise_street'."""
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
