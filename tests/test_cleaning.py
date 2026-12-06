# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Unit tests for src/cleaning.py. They use tiny hand-made tables, so they run
in a second and do not need the real data (this is what CI runs)."""

import numpy as np
import pandas as pd
import pytest

from src import cleaning as c
from src import config


def make_raw(**overrides):
    """Build a small raw-looking table with every column cleaning needs."""
    base = {
        "unique_key": ["1", "2", "3"],
        "created_date": ["2023-01-09T10:00:00.000", "2023-01-09T11:00:00.000", "2023-01-09T12:00:00.000"],
        "closed_date": ["2023-01-09T12:00:00.000", "2023-01-12T11:00:00.000", None],
        "agency": ["NYPD", " nypd", "HPD"],
        "complaint_type": ["Noise - Residential", "Illegal Parking", "HEAT/HOT WATER"],
        "descriptor": ["Loud Music/Party", "Blocked Hydrant", "ENTIRE BUILDING"],
        "location_type": ["Street", "Sidewalk", "RESIDENTIAL BUILDING"],
        "incident_zip": ["11205", "11205-1234", "N/A"],
        "incident_address": ["39 AUBURN PLACE", "1 MAIN ST", "2 MAIN ST"],
        "address_type": ["ADDRESS", "ADDRESS", "ADDRESS"],
        "city": ["BROOKLYN", "Brooklyn", None],
        "status": ["Closed", "Closed", "Open"],
        "resolution_description": ["done", "done", None],
        "resolution_action_updated_date": [None, None, None],
        "community_board": ["02 BROOKLYN", "02 BROOKLYN", "Unspecified BRONX"],
        "borough": ["BROOKLYN", "brooklyn ", "Unspecified"],
        "open_data_channel_type": ["PHONE", "ONLINE", "UNKNOWN"],
        "latitude": ["40.69", "40.70", "0"],
        "longitude": ["-73.97", "-73.98", "0"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_select_columns_raises_on_missing_column():
    with pytest.raises(KeyError, match="missing required columns"):
        c.select_columns(pd.DataFrame({"unique_key": [1]}))


def test_normalize_text_trims_collapses_and_uppercases():
    out = c.normalize_text(pd.Series(["  west  195 street ", None]))
    assert out.iloc[0] == "WEST 195 STREET"
    assert pd.isna(out.iloc[1])


def test_replace_placeholders_makes_nan():
    out = c.replace_placeholders(pd.Series(["Unspecified", "n/a ", "BRONX"]))
    assert out.isna().tolist() == [True, True, False]


def test_parse_dates_turns_bad_values_into_nat():
    df = pd.DataFrame({"d": ["2023-01-09T10:00:00.000", "not a date"]})
    out = c.parse_dates(df, ["d"])
    assert pd.api.types.is_datetime64_any_dtype(out["d"])
    assert out["d"].isna().tolist() == [False, True]
    assert df["d"].iloc[1] == "not a date"  # input not modified


def test_clean_zip_handles_zip4_float_and_invalid():
    out = c.clean_zip(pd.Series(["11205-1234", "10001.0", "00000", "ABCDE", "90210", None]))
    assert out.iloc[0] == "11205"
    assert out.iloc[1] == "10001"
    assert out.iloc[2:].isna().all()  # 00000 / letters / non-NYC / missing


def test_standardize_location_type_merges_spellings_and_keeps_unknown():
    out = c.standardize_location_type(pd.Series(["Street", "sidewalk ", "Comercial", "Subway"]))
    assert out.tolist() == ["STREET/SIDEWALK", "STREET/SIDEWALK", "COMMERCIAL", "SUBWAY"]


def test_clean_coordinates_removes_points_outside_nyc():
    df = pd.DataFrame({"latitude": ["40.7", "0", "abc"], "longitude": ["-73.9", "0", "-73.9"]})
    out = c.clean_coordinates(df)
    assert out["latitude"].iloc[0] == pytest.approx(40.7)
    assert out[["latitude", "longitude"]].iloc[1:].isna().all().all()


def test_remove_duplicates_counts_both_kinds():
    df = pd.DataFrame({
        "unique_key": [1, 1, 2, 3],
        "created_date": ["t1", "t1", "t2", "t2"],
        "complaint_type": ["A", "A", "B", "B"],
        "descriptor": ["x", "x", "y", "y"],
        "incident_address_key": ["a", "a", "b", "b"],
    })
    out, counts = c.remove_duplicates(df)
    assert counts == {"duplicate_keys": 1, "duplicate_content": 1}
    assert out["unique_key"].tolist() == [1, 2]


def test_add_resolution_hours_flags_negative_and_outliers():
    df = pd.DataFrame({
        "created_date": pd.to_datetime(["2023-01-01 00:00", "2023-01-02 00:00", "2023-01-01 00:00"]),
        "closed_date": pd.to_datetime(["2023-01-01 06:00", "2023-01-01 00:00", "2023-12-01 00:00"]),
    })
    out = c.add_resolution_hours(df)
    assert out["resolution_hours"].iloc[0] == pytest.approx(6.0)
    assert np.isnan(out["resolution_hours"].iloc[1])
    assert out["invalid_close_time"].tolist() == [False, True, False]
    assert out["is_resolution_outlier"].tolist() == [False, False, True]


def test_split_rejected_gives_reasons():
    df = pd.DataFrame({
        "created_date": pd.to_datetime(["2023-01-01", None, "2023-01-01"]),
        "closed_date": pd.to_datetime(["2023-01-02", "2023-01-02", None]),
        "status": ["Closed", "Closed", "Closed"],
        "invalid_close_time": [False, False, False],
    })
    kept, rejected = c.split_rejected(df)
    assert len(kept) == 1
    assert rejected["reject_reason"].tolist() == ["missing_created_date", "closed_without_closed_date"]


def test_clean_end_to_end_on_small_table():
    raw = make_raw()
    clean_df, rejected, counts = c.clean(raw)
    assert len(clean_df) == 3 and rejected.empty
    assert set(clean_df["agency"]) == {"NYPD", "HPD"}           # ' nypd' fixed
    assert clean_df["borough"].tolist()[:2] == ["BROOKLYN", "BROOKLYN"]
    assert pd.isna(clean_df["borough"].iloc[2])                   # 'Unspecified' -> NaN
    assert clean_df["incident_zip"].tolist()[:2] == ["11205", "11205"]
    assert clean_df["resolution_hours"].iloc[0] == pytest.approx(2.0)
    assert counts["rows_rejected"] == 0
    assert list(raw["agency"]) == ["NYPD", " nypd", "HPD"]        # raw untouched
    assert set(config.KEEP_COLUMNS) <= set(clean_df.columns)
