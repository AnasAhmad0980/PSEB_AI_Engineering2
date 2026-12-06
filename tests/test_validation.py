# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Unit tests for src/validation.py."""

import pandas as pd
import pytest

from src import validation as v
from src.cleaning import clean
from tests.test_cleaning import make_raw


def test_check_not_null():
    assert v.check_not_null(pd.DataFrame({"a": [1, None]}), "a").tolist() == [True, False]


def test_check_unique_marks_all_copies():
    assert v.check_unique(pd.DataFrame({"a": [1, 1, 2]}), "a").tolist() == [False, False, True]


def test_check_in_range_handles_text_and_nulls():
    df = pd.DataFrame({"x": ["5", "50", "abc", None]})
    assert v.check_in_range(df, "x", 0, 10).tolist() == [True, False, False, True]
    assert v.check_in_range(df, "x", 0, 10, allow_null=False).tolist()[-1] is False


def test_check_allowed():
    df = pd.DataFrame({"b": ["BRONX", "Mars", None]})
    assert v.check_allowed(df, "b", {"BRONX"}, allow_null=False).tolist() == [True, False, False]


def test_check_datetime_type():
    df = pd.DataFrame({"d": ["2023-01-01T00:00:00.000", "yesterday"]})
    assert v.check_datetime(df, "d").tolist() == [True, False]


def test_check_regex_zip_format():
    df = pd.DataFrame({"z": ["11205", "1120", "N/A", None]})
    assert v.check_regex(df, "z", r"\d{5}").tolist() == [True, False, False, True]


def test_check_date_order():
    df = pd.DataFrame({"s": ["2023-01-02", "2023-01-02", "2023-01-02"],
                       "e": ["2023-01-03", "2023-01-01", None]})
    assert v.check_date_order(df, "s", "e").tolist() == [True, False, True]


def test_summarize_row_pass_rate():
    masks = {"a": pd.Series([True, True, False, True]), "b": pd.Series([True, False, True, True])}
    results, rate = v.summarize(masks)
    assert rate == pytest.approx(0.5)
    assert [r.n_failed for r in results] == [1, 1]


def test_raw_rules_on_small_table():
    _, rate = v.summarize(v.raw_rules(make_raw()))
    # row 2 has borough 'brooklyn ' (wrong case + space) and row 3 has
    # 'Unspecified' and lat/lon 0 -> only row 1 passes every raw rule
    assert rate == pytest.approx(1 / 3)


def test_validate_clean_passes_on_cleaned_data():
    clean_df, _, _ = clean(make_raw())
    results, rate = v.validate_clean(clean_df)
    assert rate == 1.0 and all(r.n_failed == 0 for r in results)


def test_validate_clean_fails_loudly_on_bad_data():
    clean_df, _, _ = clean(make_raw())
    broken = clean_df.copy()
    broken.loc[0, "borough"] = "ATLANTIS"
    broken.loc[1, "unique_key"] = broken.loc[0, "unique_key"]
    with pytest.raises(v.DataValidationError, match="borough_allowed_or_missing.*|unique_key_unique.*"):
        v.validate_clean(broken)


def test_quality_gate_blocks_low_pass_rate():
    v.quality_gate(0.95, threshold=0.9)  # passes silently
    with pytest.raises(v.QualityGateError, match="QUALITY GATE FAILED"):
        v.quality_gate(0.5, threshold=0.9)
    with pytest.raises(ValueError):
        v.quality_gate(0.5, threshold=1.5)
