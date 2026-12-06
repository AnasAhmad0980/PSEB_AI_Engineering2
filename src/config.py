# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Central place for paths and constants shared by every script.

Keeping these in one file means a TA can see every "magic number"
(thresholds, cut-offs, column lists) in one place.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "cleaned"
NEW_DIR = ROOT / "data" / "new"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"
MODEL_DIR = ROOT / "models"
SQL_DIR = ROOT / "sql"
DOCS_DIR = ROOT / "docs"

RAW_GLOB = "nyc311_*.csv.gz"
POPULATION_FILE = RAW_DIR / "borough_population_2020.csv"
CLEAN_FILE = CLEAN_DIR / "nyc311_clean.csv"
REJECTED_FILE = CLEAN_DIR / "rejected_rows.csv"
SQLITE_FILE = CLEAN_DIR / "nyc311.sqlite"
METRICS_FILE = REPORT_DIR / "metrics.json"
MODEL_FILE = MODEL_DIR / "closure_pipeline.joblib"

# ---------------------------------------------------------------- data rules
# Columns we keep after cleaning. Everything else is either >99% empty
# (taxi / bridge / vehicle fields), a duplicate of another column
# (agency_name, location, park_borough) or free text we do not analyse.
KEEP_COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "complaint_type",
    "descriptor",
    "location_type",
    "incident_zip",
    "address_type",
    "city",
    "status",
    "resolution_description",
    "resolution_action_updated_date",
    "community_board",
    "borough",
    "open_data_channel_type",
    "latitude",
    "longitude",
]

DATE_COLUMNS = ["created_date", "closed_date", "resolution_action_updated_date"]

VALID_BOROUGHS = {"BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"}
VALID_CHANNELS = {"ONLINE", "PHONE", "MOBILE", "UNKNOWN", "OTHER"}
VALID_STATUSES = {"Closed", "In Progress", "Pending", "Open", "Assigned", "Started", "Unspecified"}

# Rough bounding box of New York City (WGS84 degrees).
NYC_LAT_RANGE = (40.49, 40.92)
NYC_LON_RANGE = (-74.27, -73.68)
# NYC ZIP codes all fall in this numeric range.
NYC_ZIP_RANGE = (10000, 11697)

# A request taking longer than this is kept but flagged as an outlier
# (real long-running housing / building cases exist, so we do not delete them).
OUTLIER_HOURS = 24 * 90  # 90 days

# Quality gate: minimum share of RAW rows that must pass every row-level check.
QUALITY_GATE_THRESHOLD = 0.90

# ---------------------------------------------------------------- ML settings
TARGET = "closed_within_24h"
TARGET_HOURS = 24
# Time-based split: everything created before this date is training data.
SPLIT_DATE = "2023-08-01"
RANDOM_STATE = 42
