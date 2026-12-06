# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Tests for the NumPy / Pandas helpers in src/analysis.py."""

import numpy as np
import pandas as pd
import pytest

from src import analysis


def test_haversine_zero_distance_and_known_value():
    d = analysis.haversine_km(np.array([40.7128, 40.7128 + 1.0]), np.array([-74.0060, -74.0060]))
    assert d[0] == pytest.approx(0.0, abs=1e-9)
    assert d[1] == pytest.approx(111.2, rel=0.01)  # 1 degree of latitude ~ 111 km


def test_haversine_propagates_nan():
    assert np.isnan(analysis.haversine_km(np.array([np.nan]), np.array([-74.0]))[0])


def test_add_analysis_columns_flags_24h_and_keeps_nan():
    df = pd.DataFrame({
        "resolution_hours": [2.0, 48.0, np.nan],
        "latitude": [40.7, 40.8, np.nan],
        "longitude": [-73.9, -73.9, np.nan],
        "created_date": pd.to_datetime(["2023-01-09 10:00", "2023-01-09 23:00", "2023-01-10 00:00"]),
    })
    out = analysis.add_analysis_columns(df)
    assert out["within_24h"].iloc[:2].tolist() == [1.0, 0.0]
    assert np.isnan(out["within_24h"].iloc[2])
    assert out["created_hour"].tolist() == [10, 23, 0]
    assert out["log_resolution_hours"].iloc[0] == pytest.approx(np.log(3.0))


def test_summary_by_agency_sorted_slowest_first():
    df = pd.DataFrame({
        "unique_key": [1, 2, 3],
        "agency": ["A", "A", "B"],
        "resolution_hours": [1.0, 3.0, 100.0],
        "within_24h": [1.0, 1.0, 0.0],
        "closed_date": pd.to_datetime(["2023-01-01", "2023-01-01", None]),
    })
    out = analysis.summary_by_agency(df)
    assert out["agency"].tolist() == ["B", "A"]
    assert out.loc[out["agency"] == "A", "median_hours"].item() == 2.0
    assert out.loc[out["agency"] == "B", "pct_still_open"].item() == 100.0
