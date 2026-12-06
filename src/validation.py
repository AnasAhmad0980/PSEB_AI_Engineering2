# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Validation checks (null, type, range, allowed-values, uniqueness, order).

Each ``check_*`` function returns a boolean Series: True = the row PASSES.
Row-level masks let us compute a per-row pass rate (used by the quality gate)
as well as a per-check failure count (used in the data-quality report).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config


class DataValidationError(ValueError):
    """Raised when cleaned data breaks a rule that must never be broken."""


class QualityGateError(RuntimeError):
    """Raised when the raw-data pass rate is below the chosen threshold."""


@dataclass
class CheckResult:
    """Outcome of one validation check."""

    name: str
    n_checked: int
    n_failed: int

    @property
    def pass_rate(self) -> float:
        """Share of rows that passed (1.0 when there are no rows)."""
        return 1.0 if self.n_checked == 0 else 1 - self.n_failed / self.n_checked


# ------------------------------------------------------------------ checks
def check_not_null(df: pd.DataFrame, column: str) -> pd.Series:
    """Row passes if ``column`` has a value."""
    return df[column].notna()


def check_unique(df: pd.DataFrame, column: str) -> pd.Series:
    """Row passes if its value in ``column`` appears only once."""
    return ~df[column].duplicated(keep=False)


def check_in_range(df: pd.DataFrame, column: str, low: float, high: float,
                   allow_null: bool = True) -> pd.Series:
    """Row passes if ``column`` is a number between ``low`` and ``high``.

    Text that is not a number fails. Missing values pass when ``allow_null``.
    """
    values = pd.to_numeric(df[column], errors="coerce")
    ok = values.between(low, high)
    if allow_null:
        ok = ok | df[column].isna()
    return ok


def check_allowed(df: pd.DataFrame, column: str, allowed, allow_null: bool = True) -> pd.Series:
    """Row passes if ``column`` is one of the ``allowed`` values."""
    ok = df[column].isin(allowed)
    if allow_null:
        ok = ok | df[column].isna()
    return ok


def check_datetime(df: pd.DataFrame, column: str, allow_null: bool = True) -> pd.Series:
    """Row passes if ``column`` can be read as a date/time (type check)."""
    parsed = pd.to_datetime(df[column], errors="coerce", format="ISO8601")
    ok = parsed.notna()
    if allow_null:
        ok = ok | df[column].isna()
    return ok


def check_regex(df: pd.DataFrame, column: str, pattern: str, allow_null: bool = True) -> pd.Series:
    """Row passes if ``column`` fully matches ``pattern`` (format check)."""
    ok = df[column].astype("string").str.fullmatch(pattern).fillna(False).astype(bool)
    if allow_null:
        ok = ok | df[column].isna()
    return ok


def check_date_order(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Row passes if ``end`` is not before ``start`` (missing values pass)."""
    s = pd.to_datetime(df[start], errors="coerce", format="ISO8601")
    e = pd.to_datetime(df[end], errors="coerce", format="ISO8601")
    return ~(e < s)


# ------------------------------------------------------------------ rule sets
def raw_rules(df: pd.DataFrame) -> dict:
    """Row-level rules applied to the RAW table (all columns still text).

    These measure how dirty the input is; they drive the quality gate.
    """
    return {
        "unique_key_not_null": check_not_null(df, "unique_key"),
        "unique_key_unique": check_unique(df, "unique_key"),
        "created_date_is_datetime": check_datetime(df, "created_date", allow_null=False),
        "closed_after_created": check_date_order(df, "created_date", "closed_date"),
        "complaint_type_not_null": check_not_null(df, "complaint_type"),
        "borough_allowed": check_allowed(df, "borough", config.VALID_BOROUGHS, allow_null=False),
        "zip_is_5_digits": check_regex(df, "incident_zip", r"\d{5}", allow_null=True),
        "latitude_in_nyc": check_in_range(df, "latitude", *config.NYC_LAT_RANGE),
        "longitude_in_nyc": check_in_range(df, "longitude", *config.NYC_LON_RANGE),
        "status_allowed": check_allowed(df, "status", config.VALID_STATUSES, allow_null=False),
    }


def clean_rules(df: pd.DataFrame) -> dict:
    """Rules the CLEANED table must satisfy 100% (otherwise cleaning is buggy)."""
    return {
        "unique_key_unique": check_unique(df, "unique_key"),
        "created_date_not_null": check_not_null(df, "created_date"),
        "created_date_is_datetime": pd.Series(
            pd.api.types.is_datetime64_any_dtype(df["created_date"]), index=df.index),
        "closed_after_created": check_date_order(df, "created_date", "closed_date"),
        "resolution_hours_non_negative": check_in_range(df, "resolution_hours", 0, np.inf),
        "borough_allowed_or_missing": check_allowed(df, "borough", config.VALID_BOROUGHS),
        "channel_allowed": check_allowed(df, "open_data_channel_type", config.VALID_CHANNELS,
                                         allow_null=False),
        "zip_in_nyc_range": check_in_range(df, "incident_zip", *config.NYC_ZIP_RANGE),
        "latitude_in_nyc": check_in_range(df, "latitude", *config.NYC_LAT_RANGE),
        "longitude_in_nyc": check_in_range(df, "longitude", *config.NYC_LON_RANGE),
        "status_allowed": check_allowed(df, "status", config.VALID_STATUSES, allow_null=False),
    }


# ------------------------------------------------------------------ runners
def summarize(masks: dict):
    """Turn {name: pass-mask} into (list[CheckResult], row_pass_rate).

    ``row_pass_rate`` is the share of rows that pass EVERY check.
    """
    results = [CheckResult(name, int(m.size), int((~m).sum())) for name, m in masks.items()]
    if not masks:
        return results, 1.0
    all_pass = np.logical_and.reduce([m.to_numpy() for m in masks.values()])
    row_pass_rate = float(all_pass.mean()) if all_pass.size else 1.0
    return results, row_pass_rate


def validate_clean(df: pd.DataFrame):
    """Validate the cleaned table and raise loudly if any rule is broken.

    Raises:
        DataValidationError: listing every failed check and how many rows fail.
    """
    results, rate = summarize(clean_rules(df))
    failed = [r for r in results if r.n_failed > 0]
    if failed:
        details = ", ".join(f"{r.name}: {r.n_failed} rows" for r in failed)
        raise DataValidationError(f"Cleaned data failed validation -> {details}")
    return results, rate


def quality_gate(pass_rate: float, threshold: float = config.QUALITY_GATE_THRESHOLD) -> None:
    """Stop the pipeline if the raw pass rate is below ``threshold``.

    Raises:
        QualityGateError: with the actual rate and the threshold in the message.
    """
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    if pass_rate < threshold:
        raise QualityGateError(
            f"QUALITY GATE FAILED: only {pass_rate:.1%} of raw rows passed validation "
            f"(threshold {threshold:.0%}). See the metrics file for the failing checks."
        )
