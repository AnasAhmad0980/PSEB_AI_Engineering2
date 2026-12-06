# Author: Anas Ahmad | Roll No: 23pwbcs0980 | Date: 2026-12-06
"""Inspect the raw data and write its schema to docs/schema.md.

The table combines facts measured from the data (inferred type, missing
count, number of distinct values, example values) with hand-written meaning,
units and allowed values taken from the NYC Open Data data dictionary.

Usage:
    python -m src.schema
"""

import pandas as pd

from src import config
from src.load import load_raw

# column -> (meaning, unit / format, allowed values or rule)
DESCRIPTIONS = {
    "unique_key": ("ID of the service request", "integer ID", "unique, not null"),
    "created_date": ("When the request was created", "local NYC time, ISO 8601", "not null"),
    "closed_date": ("When the request was closed", "local NYC time, ISO 8601", ">= created_date; null if still open"),
    "agency": ("Agency code responsible", "code", "e.g. NYPD, HPD, DSNY, DOT, DEP"),
    "agency_name": ("Full agency name", "text", "1:1 with agency (dropped)"),
    "complaint_type": ("Top-level complaint category", "text", "~180 categories, not null"),
    "descriptor": ("Sub-category of the complaint", "text", "depends on complaint_type"),
    "descriptor_2": ("Second-level detail (newer field)", "text", "mostly empty (dropped)"),
    "location_type": ("Type of place", "text", "inconsistent spellings (standardised)"),
    "incident_zip": ("ZIP code of incident", "5-digit text", "10000-11697 (NYC)"),
    "incident_address": ("House number + street", "text", "free text"),
    "street_name": ("Street name", "text", "free text (dropped)"),
    "cross_street_1": ("Cross street 1", "text", "free text (dropped)"),
    "cross_street_2": ("Cross street 2", "text", "free text (dropped)"),
    "intersection_street_1": ("Intersection street 1", "text", "free text (dropped)"),
    "intersection_street_2": ("Intersection street 2", "text", "free text (dropped)"),
    "address_type": ("How the location was given", "category", "ADDRESS, INTERSECTION, BLOCKFACE, PLACENAME, UNRECOGNIZED"),
    "city": ("City / neighbourhood name", "text", "mixed neighbourhood + borough names"),
    "landmark": ("Landmark / street name", "text", "free text (dropped)"),
    "facility_type": ("Facility type", "category", ">99% empty (dropped)"),
    "status": ("Current status", "category", "Closed, In Progress, Pending, Open, Assigned, Started, Unspecified"),
    "due_date": ("Agency due date", "ISO 8601", ">99% empty, outcome field (dropped)"),
    "resolution_description": ("What the agency did", "text", "OUTCOME field - leaks target"),
    "resolution_action_updated_date": ("Last resolution update", "ISO 8601", "OUTCOME field - leaks target"),
    "community_board": ("Community board", "'NN BOROUGH'", "59 boards + 'Unspecified'"),
    "council_district": ("City council district", "integer", "1-51 (dropped)"),
    "police_precinct": ("Police precinct", "text", "'Precinct NN' (dropped)"),
    "bbl": ("Borough-Block-Lot tax ID", "10-digit number", "dropped"),
    "borough": ("Borough", "category", "BRONX, BROOKLYN, MANHATTAN, QUEENS, STATEN ISLAND"),
    "x_coordinate_state_plane": ("X coordinate", "feet, NY State Plane (NAD83)", "dropped - duplicate of longitude"),
    "y_coordinate_state_plane": ("Y coordinate", "feet, NY State Plane (NAD83)", "dropped - duplicate of latitude"),
    "open_data_channel_type": ("How the request was submitted", "category", "ONLINE, PHONE, MOBILE, UNKNOWN, OTHER"),
    "park_facility_name": ("Park name", "text", "mostly 'Unspecified' (dropped)"),
    "park_borough": ("Borough (park field)", "category", "copy of borough (dropped)"),
    "vehicle_type": ("Vehicle type (taxi)", "category", ">99% empty (dropped)"),
    "taxi_company_borough": ("Taxi company borough", "category", ">99% empty (dropped)"),
    "taxi_pick_up_location": ("Taxi pick-up location", "text", ">99% empty (dropped)"),
    "bridge_highway_name": ("Bridge / highway name", "text", ">99% empty (dropped)"),
    "bridge_highway_direction": ("Bridge / highway direction", "text", ">99% empty (dropped)"),
    "road_ramp": ("Road or ramp", "category", ">99% empty (dropped)"),
    "bridge_highway_segment": ("Bridge / highway segment", "text", ">99% empty (dropped)"),
    "latitude": ("Latitude", "degrees (WGS84)", "40.49 - 40.92"),
    "longitude": ("Longitude", "degrees (WGS84)", "-74.27 - -73.68"),
    "location": ("'POINT (lon lat)' text", "WKT", "duplicate of lat/lon (dropped)"),
    "source_file": ("Raw file the row came from (added by loader)", "file name", "lineage only"),
}


def infer_type(series: pd.Series) -> str:
    """Guess the logical type of a text column: integer, float, datetime or text."""
    values = series.dropna()
    if values.empty:
        return "empty"
    sample = values.head(2000)
    if pd.to_numeric(sample, errors="coerce").notna().all():
        return "integer" if sample.str.fullmatch(r"-?\d+").all() else "float"
    if sample.str.match(r"^\d{4}-\d{2}-\d{2}T").all():
        return "datetime"
    return "text"


def profile(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one row per column with type, missing count/% and distinct values."""
    rows = []
    for col in raw.columns:
        s = raw[col]
        examples = s.dropna().astype(str).value_counts().head(3).index.tolist()
        meaning, unit, allowed = DESCRIPTIONS.get(col, ("", "", ""))
        rows.append({
            "column": col,
            "inferred_type": infer_type(s),
            "missing": int(s.isna().sum()),
            "missing_pct": round(100 * s.isna().mean(), 1),
            "n_unique": int(s.nunique()),
            "examples": "; ".join(e[:30] for e in examples),
            "meaning": meaning,
            "unit_format": unit,
            "allowed_values_rule": allowed,
        })
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in table.iterrows():
        cells = [str(v).replace("|", "/") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    raw = load_raw()
    table = profile(raw)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.REPORT_DIR / "raw_profile.csv", index=False)
    header = (
        "# Raw data schema - NYC 311 Service Requests (sample of 7 days, 2023)\n\n"
        "_Generated by `python -m src.schema` from the files in `data/raw/`. "
        "Measured columns (type, missing, unique, examples) come from the data; "
        "meaning, unit and allowed values come from the NYC Open Data data dictionary._\n\n"
        f"* Rows: **{len(raw):,}**  |  Columns: **{raw.shape[1]}** "
        "(44 from the API + `source_file` added by the loader)\n"
        f"* Files: {', '.join(sorted(raw['source_file'].unique()))}\n"
        "* All values are read as text first; types are fixed in `src/cleaning.py`.\n"
        "* Columns marked *(dropped)* are not kept in the cleaned table (see docs/assumptions.md).\n\n"
    )
    out = config.DOCS_DIR / "schema.md"
    out.write_text(header + to_markdown(table) + "\n", encoding="utf-8")
    print(f"Schema for {raw.shape[1]} columns written to {out}")


if __name__ == "__main__":
    main()
