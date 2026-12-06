# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Download the raw NYC 311 sample used in this project.

Source  : NYC Open Data - "311 Service Requests from 2010 to Present"
          https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9
API     : Socrata SODA endpoint https://data.cityofnewyork.us/resource/erm2-nwe9.csv
Licence : NYC Open Data Terms of Use (public data, free to use, no restrictions)

We download every request created on 7 fixed days of 2023 (one per weekday,
spread across the seasons). Each day is saved byte-for-byte as returned by the
API (only gzip-compressed) so the raw files are never edited.

Usage:
    python -m src.download_data            # skips days that already exist
    python -m src.download_data --force    # re-download everything
"""

import argparse
import gzip
import sys
import time
from pathlib import Path

import requests

API_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Seven days spread over the year (different seasons). The order of weekdays is
# mixed on purpose: Part B uses a time-based split (Jan-Jul = train,
# Aug-Oct = test), and we want BOTH weekdays and weekends in the training data.
SAMPLE_DAYS = [
    "2023-01-09",  # Monday
    "2023-02-25",  # Saturday
    "2023-04-05",  # Wednesday
    "2023-05-21",  # Sunday
    "2023-07-07",  # Friday
    "2023-08-17",  # Thursday  (test period)
    "2023-10-03",  # Tuesday   (test period)
]


# A later day that is NEVER used for cleaning stats or training. A small
# sample of it becomes the "new rows" file that predict.py scores.
UNSEEN_DAY = "2023-12-12"  # Tuesday
NEW_DIR = RAW_DIR.parent / "new"
UNSEEN_SAMPLE_SIZE = 300
# Columns that only exist AFTER a request is handled. They are removed from the
# new-rows file (a brand-new request would not have them) and kept separately
# so we can check the predictions afterwards.
OUTCOME_COLUMNS = ["closed_date", "status", "resolution_description",
                   "resolution_action_updated_date", "due_date"]


def raw_path_for(day: str) -> Path:
    """Return the file path where the raw CSV for ``day`` is stored."""
    return RAW_DIR / f"nyc311_{day}.csv.gz"


def download_day(day: str, timeout: int = 120, retries: int = 4) -> bytes:
    """Download all 311 requests created on ``day`` (YYYY-MM-DD) as CSV bytes.

    The public API sometimes answers 503 (busy), so we retry a few times,
    waiting longer after each failure (5s, 10s, 20s ...).
    """
    for attempt in range(1, retries + 1):
        try:
            return _download_once(day, timeout)
        except (requests.RequestException, RuntimeError) as err:
            if attempt == retries:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f"(attempt {attempt} failed: {err.__class__.__name__}; retry in {wait}s)", end=" ")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _download_once(day: str, timeout: int) -> bytes:
    """Make a single API request for ``day`` and return the CSV bytes."""
    params = {
        "$where": f"created_date between '{day}T00:00:00' and '{day}T23:59:59'",
        "$order": "unique_key",  # stable order -> same file every run
        "$limit": 50000,  # one day is ~9k rows, so one page is enough
    }
    response = requests.get(API_URL, params=params, timeout=timeout)
    response.raise_for_status()  # fail loudly on HTTP errors
    if not response.content.startswith(b'"unique_key"'):
        raise RuntimeError(f"Unexpected response for {day}: {response.text[:200]}")
    return response.content


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument("--skip-unseen", action="store_true", help="do not build data/new/")
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for day in SAMPLE_DAYS:
        path = raw_path_for(day)
        if path.exists() and not args.force:
            print(f"[skip] {path.name} already exists")
            continue
        print(f"[get ] {day} ...", end=" ", flush=True)
        try:
            content = download_day(day)
        except (requests.RequestException, RuntimeError) as err:
            print(f"FAILED: {err}")
            return 1
        # mtime=0 makes the gzip bytes identical for identical content.
        with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
            gz.write(content)
        size_kb = len(content) // 1024
        print(f"{size_kb} KB -> {path.name}")
    if not args.skip_unseen:
        return build_unseen_sample(force=args.force)
    return 0


def build_unseen_sample(force: bool = False) -> int:
    """Download UNSEEN_DAY and write a 300-row 'new requests' file + its labels."""
    import io

    import pandas as pd  # imported here so the raw download needs only requests

    rows_path = NEW_DIR / "unseen_requests.csv"
    labels_path = NEW_DIR / "unseen_labels.csv"
    if rows_path.exists() and labels_path.exists() and not force:
        print(f"[skip] {rows_path.name} already exists")
        return 0
    print(f"[get ] unseen day {UNSEEN_DAY} ...", end=" ", flush=True)
    try:
        content = download_day(UNSEEN_DAY)
    except (requests.RequestException, RuntimeError) as err:
        print(f"FAILED: {err}")
        return 1
    day = pd.read_csv(io.BytesIO(content), dtype=str)
    sample = day.sample(n=UNSEEN_SAMPLE_SIZE, random_state=42).sort_values("unique_key")
    NEW_DIR.mkdir(parents=True, exist_ok=True)
    sample.drop(columns=OUTCOME_COLUMNS).to_csv(rows_path, index=False)
    sample[["unique_key", "created_date", "closed_date", "status"]].to_csv(labels_path, index=False)
    print(f"{len(sample)} rows -> {rows_path.name} (+ {labels_path.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
