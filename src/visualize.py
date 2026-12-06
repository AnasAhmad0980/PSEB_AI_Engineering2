# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Charts for Part A. Every chart has a title, labelled axes with units and a
one-sentence caption (stored in CAPTIONS and printed in the README)."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")  # avoid cache warnings

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw to files, no window needed (works on servers / CI)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

CAPTIONS = {}


def _save(fig, name: str, caption: str, out_dir=config.FIG_DIR):
    """Save ``fig`` as PNG, remember its caption and close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    CAPTIONS[name] = caption
    return path


def plot_median_resolution_by_agency(agency_table: pd.DataFrame):
    """Horizontal bar chart of median hours-to-close per agency."""
    table = agency_table[agency_table["requests"] >= 100].sort_values("median_hours")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(table["agency"], table["median_hours"], color="#3b75af")
    ax.axvline(24, color="red", linestyle="--", label="24-hour mark")
    ax.set_xscale("log")
    ax.set_title("Median time to close a 311 request, by agency (agencies with 100+ requests)")
    ax.set_xlabel("Median resolution time (hours, log scale)")
    ax.set_ylabel("Agency")
    ax.legend()
    slowest = table.iloc[-1]
    fastest = table.iloc[0]
    return _save(fig, "fig1_median_resolution_by_agency",
                 f"{fastest['agency']} requests close in a median of {fastest['median_hours']:.1f} h while "
                 f"{slowest['agency']} takes {slowest['median_hours']:.0f} h, so the responsible agency "
                 "is the strongest single driver of how fast a request is closed.")


def plot_resolution_distribution(df: pd.DataFrame):
    """Histogram of resolution time on a log scale with the 24 h target line."""
    hours = df["resolution_hours"].dropna()
    hours = hours[hours > 0]
    bins = np.logspace(np.log10(hours.min()), np.log10(hours.max()), 60)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(hours, bins=bins, color="#55a868", edgecolor="white")
    ax.axvline(24, color="red", linestyle="--", label="24 h (ML target threshold)")
    ax.axvline(config.OUTLIER_HOURS, color="black", linestyle=":", label="90 days (outlier flag)")
    ax.set_xscale("log")
    ax.set_title("Distribution of resolution time for closed 311 requests")
    ax.set_xlabel("Resolution time (hours, log scale)")
    ax.set_ylabel("Number of requests")
    ax.legend()
    share = (df["resolution_hours"] <= 24).sum() / df["resolution_hours"].notna().sum()
    return _save(fig, "fig2_resolution_time_distribution",
                 f"Resolution time is extremely right-skewed and bimodal: {share:.0%} of closed "
                 "requests close within 24 h, but a long tail runs for weeks or months.")


def plot_hourly_volume(hourly: pd.DataFrame):
    """Line chart: requests per hour of day for each submission channel."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for channel in hourly.columns:
        ax.plot(hourly.index, hourly[channel], marker="o", markersize=3, label=channel)
    ax.set_title("When 311 requests are created, by submission channel")
    ax.set_xlabel("Hour of day created (0-23, local NYC time)")
    ax.set_ylabel("Number of requests (7 sampled days)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(title="Channel")
    return _save(fig, "fig3_requests_by_hour_and_channel",
                 "Phone requests peak in the late morning (10:00-13:00) and fade in the evening, "
                 "while online and mobile requests climb again around 21:00-22:00, when night-time "
                 "noise complaints are filed.")


def plot_missing_before_after(missing: pd.DataFrame):
    """Grouped bar chart of % missing per column before vs after cleaning."""
    table = missing[(missing["raw_missing_pct"] > 0) | (missing["clean_missing_pct"] > 0)]
    table = table.sort_values("clean_missing_pct", ascending=False)
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - 0.27, table["raw_missing_pct"], width=0.27, label="Raw (true blanks)")
    ax.bar(x, table["raw_missing_incl_placeholders_pct"], width=0.27,
           label="Raw incl. placeholders ('Unspecified', 'N/A')")
    ax.bar(x + 0.27, table["clean_missing_pct"], width=0.27, label="Cleaned")
    ax.set_xticks(x)
    ax.set_xticklabels(table["column"], rotation=45, ha="right")
    ax.set_title("Missing values per column before and after cleaning")
    ax.set_xlabel("Column")
    ax.set_ylabel("Missing values (% of rows)")
    ax.legend()
    return _save(fig, "fig4_missing_before_after",
                 "Placeholders such as 'Unspecified' hide missing descriptors and boroughs in the raw "
                 "file (orange > blue); cleaning counts them as missing, while rejecting impossible "
                 "rows and removing duplicates lowers missing closed dates.")


def plot_requests_per_10k(sql_result: pd.DataFrame):
    """Bar chart of the SQLite join result: requests per 10k residents."""
    table = sql_result.sort_values("requests_per_10k_residents")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(table["borough"], table["requests_per_10k_residents"], color="#c44e52")
    ax.set_title("311 requests per 10,000 residents by borough (7 sampled days, 2023)")
    ax.set_xlabel("Requests per 10,000 residents (2020 Census population)")
    ax.set_ylabel("Borough")
    top = table.iloc[-1]
    return _save(fig, "fig5_requests_per_10k_by_borough",
                 f"After adjusting for population, {top['borough'].title()} files the most requests "
                 f"per resident ({top['requests_per_10k_residents']:.0f} per 10k), so raw counts alone "
                 "would rank boroughs differently.")
