# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Pandas / NumPy summaries of the cleaned 311 data.

Each function returns a DataFrame so it can be saved to CSV and tested.
"""

import numpy as np
import pandas as pd

from src import config

# NYC City Hall - used as a reference point for a distance feature.
CITY_HALL_LAT, CITY_HALL_LON = 40.7128, -74.0060
EARTH_RADIUS_KM = 6371.0


# ------------------------------------------------------------ NumPy helpers
def haversine_km(lat, lon, ref_lat=CITY_HALL_LAT, ref_lon=CITY_HALL_LON):
    """Vectorised great-circle distance (km) from each point to a reference.

    Works on whole NumPy arrays / Series at once - no Python loop. NaN inputs
    give NaN outputs.
    """
    lat1, lon1 = np.radians(np.asarray(lat, dtype=float)), np.radians(np.asarray(lon, dtype=float))
    lat2, lon2 = np.radians(ref_lat), np.radians(ref_lon)
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns used by the summaries and charts (vectorised NumPy).

    * ``log_resolution_hours`` = log1p(hours) - squashes the long right tail
    * ``within_24h`` = 1/0/NaN via np.where (NaN when still open)
    * ``distance_to_city_hall_km`` via the haversine formula
    * ``created_hour`` / ``created_weekday`` from created_date
    """
    out = df.copy()
    hours = out["resolution_hours"].to_numpy(dtype=float)
    out["log_resolution_hours"] = np.log1p(hours)
    out["within_24h"] = np.where(np.isnan(hours), np.nan, (hours <= config.TARGET_HOURS).astype(float))
    out["distance_to_city_hall_km"] = haversine_km(out["latitude"], out["longitude"])
    out["created_hour"] = out["created_date"].dt.hour
    out["created_weekday"] = out["created_date"].dt.day_name()
    return out


def resolution_percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """Percentiles of resolution time in hours, computed with np.nanpercentile."""
    qs = [10, 25, 50, 75, 90, 99]
    values = np.nanpercentile(df["resolution_hours"].to_numpy(dtype=float), qs)
    return pd.DataFrame({"percentile": qs, "resolution_hours": np.round(values, 2)})


# ------------------------------------------------------------ Pandas summaries
def summary_by_agency(df: pd.DataFrame) -> pd.DataFrame:
    """groupby + agg: volume and speed of every agency, slowest first."""
    table = (
        df.groupby("agency")
        .agg(requests=("unique_key", "count"),
             median_hours=("resolution_hours", "median"),
             p90_hours=("resolution_hours", lambda s: s.quantile(0.9)),
             pct_within_24h=("within_24h", "mean"),
             pct_still_open=("closed_date", lambda s: s.isna().mean()))
        .sort_values("median_hours", ascending=False)
    )
    table["pct_within_24h"] = (100 * table["pct_within_24h"]).round(1)
    table["pct_still_open"] = (100 * table["pct_still_open"]).round(1)
    return table.round(2).reset_index()


def top_complaints(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """value_counts of complaint types with share of all requests."""
    counts = df["complaint_type"].value_counts()
    share = df["complaint_type"].value_counts(normalize=True)
    return pd.DataFrame({"requests": counts, "share_pct": (100 * share).round(2)}).head(n).reset_index()


def borough_complaint_pivot(df: pd.DataFrame, n_types: int = 8) -> pd.DataFrame:
    """pivot_table: borough x (top complaint types) request counts."""
    top = df["complaint_type"].value_counts().head(n_types).index
    subset = df[df["complaint_type"].isin(top)]
    return pd.pivot_table(subset, index="borough", columns="complaint_type",
                          values="unique_key", aggfunc="count", fill_value=0)


def channel_summary(df: pd.DataFrame) -> pd.DataFrame:
    """How requests arrive (phone/online/mobile) and how fast each is closed."""
    return (
        df.groupby("open_data_channel_type")
        .agg(requests=("unique_key", "count"),
             median_hours=("resolution_hours", "median"),
             pct_within_24h=("within_24h", lambda s: round(100 * s.mean(), 1)))
        .sort_values("requests", ascending=False)
        .round(2)
        .reset_index()
    )


def hourly_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Requests per hour of day, split by channel (pivot_table)."""
    return pd.pivot_table(df, index="created_hour", columns="open_data_channel_type",
                          values="unique_key", aggfunc="count", fill_value=0)


def distance_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Median resolution time by distance band from City Hall (pd.cut bins)."""
    bands = pd.cut(df["distance_to_city_hall_km"], bins=[0, 5, 10, 15, 20, 40],
                   labels=["0-5 km", "5-10 km", "10-15 km", "15-20 km", "20+ km"])
    return (
        df.assign(distance_band=bands)
        .groupby("distance_band", observed=True)
        .agg(requests=("unique_key", "count"),
             median_hours=("resolution_hours", "median"),
             pct_within_24h=("within_24h", lambda s: round(100 * s.mean(), 1)))
        .round(2)
        .reset_index()
    )


def run_all(df: pd.DataFrame, out_dir=config.REPORT_DIR) -> dict:
    """Compute every summary, save each to ``out_dir`` as CSV, return them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "summary_by_agency": summary_by_agency(df),
        "top_complaints": top_complaints(df),
        "borough_complaint_pivot": borough_complaint_pivot(df),
        "channel_summary": channel_summary(df),
        "hourly_volume_by_channel": hourly_volume(df),
        "distance_summary": distance_summary(df),
        "resolution_percentiles": resolution_percentiles(df),
    }
    for name, table in tables.items():
        keep_index = name in {"borough_complaint_pivot", "hourly_volume_by_channel"}
        table.to_csv(out_dir / f"{name}.csv", index=keep_index)
    return tables
