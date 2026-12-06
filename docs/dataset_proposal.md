# Checkpoint 0 — Dataset Proposal

**Author**: Anas Ahmad (`23pwbcs0980`)  
**Dataset**: NYC 311 Service Requests from 2010 to Present (7-day stratified 2023 operational sample + 1 unseen December 2023 day)  
**Operational Source**: City of New York — Office of Technology and Innovation (OTI), published via NYC Open Data (Socrata SODA API)  
**Source URL**: https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9  
**API Endpoint**: `https://data.cityofnewyork.us/resource/erm2-nwe9.csv`  
**Licence**: NYC Open Data Terms of Use — public-sector open data permitted for educational, research and commercial reuse with source attribution (https://opendata.cityofnewyork.us/overview/#termsofuse)  
**Access Date**: 6 December 2026  

## Scale & Column Mix
- **Raw size**: **64,281 rows × 44 operational columns** (plus `source_file` lineage tag; 62,809 cleaned rows across 7 fixed 2023 calendar days covering every weekday and all four seasons, plus 300 unseen rows from `2023-12-12` for out-of-sample scoring).
- **Field variety**:
  - **Date/time**: `created_date`, `closed_date`, `resolution_action_updated_date`, `due_date`.
  - **Numeric**: `latitude`, `longitude`, `x_coordinate_state_plane`, `y_coordinate_state_plane`, `unique_key`, plus derived `resolution_hours` and `distance_to_city_hall_km`.
  - **Categorical & text**: `agency` (14 agencies), `complaint_type` (178 types), `descriptor` (732 values), `location_type` (102 raw spellings), `borough`, `open_data_channel_type`, `status`, `incident_zip`, `address_type`, `community_board`, `city`.

## Real-World Data Quality Problems Measured
1. **Impossible timestamps**: 184 raw rows have `closed_date < created_date` (negative resolution durations down to -384 hours), and 271 rows are marked `Closed` with no `closed_date`.
2. **Hidden missing values**: Placeholder strings (`"Unspecified"`, `"N/A"`, `"UNKNOWN"`) disguise missing values in `borough` (165 rows), `descriptor`, and `location_type`.
3. **Inconsistent category spellings & typos**: 102 raw `location_type` strings include `"Street"`, `"Sidewalk"`, `"Street/Sidewalk"`, `"Comercial"` (typo), `"Residential Building/House"`, and mixed casing.
4. **Duplicate submissions**: 1,039 repeated submissions filed at the exact same second for the same complaint, descriptor, and normalised address.
5. **Extreme skew, open tickets & midnight batching**: Resolution times span seconds to >1,300 days (2,828 rows exceed 90 days), 1,004 requests remain open years later, and 5.5% of `closed_date` values sit at exact `00:00:00` from nightly batch jobs.

## Target Variable & Practical Utility (Part B)
- **Target**: `closed_within_24h` (binary classification: `1` if closed within 24 hours of creation, `0` otherwise).
- **Why it is useful & non-tutorial**: Unlike Titanic, Iris, or Boston Housing, NYC 311 is live municipal operations log data with genuine outcome leakage traps (`status`, `resolution_description`, `resolution_action_updated_date`) and seasonal concept drift. Predicting 24-hour closure at intake lets a city portal give residents honest expectations and helps dispatchers flag tickets headed for multi-day backlogs.
