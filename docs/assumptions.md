# Assumptions, Cleaning Decisions, Limitations & Model Card

**Author**: Anas Ahmad (`23pwbcs0980`) | **Date**: 2026-12-06

---

## Part A — Data-Quality Assumptions & Cleaning Decisions

### 1. Sampling & Representativeness Assumptions
- **7 fixed days across 2023 (`src/download_data.py`)**: Downloading the entire 2010–present NYC 311 archive (~36 million rows, >20 GB) is impractical for a self-contained Git repository. We pull **every** service request created on seven fixed dates (`2023-01-09` Mon, `2023-02-25` Sat, `2023-04-05` Wed, `2023-05-21` Sun, `2023-07-07` Fri, `2023-08-17` Thu, `2023-10-03` Tue — **64,281 raw rows**), plus `2023-12-12` (**300 unseen rows**) for out-of-sample inference.
- **Why weekday order is mixed across months**: Because Part B splits chronologically at `2023-08-01`, placing both weekdays and weekends inside Jan–Jul ensures the training split sees weekend noise/park patterns as well as weekday housing/parking patterns.

### 2. Cleaning Rules Applied (`src/cleaning.py`)
1. **Column selection (44 -> 18 core columns)**: Fields that are `>99%` null (`vehicle_type`, `taxi_*`, `bridge_highway_*`, `road_ramp`, `facility_type`, `due_date`) or exact duplicates of kept columns (`agency_name` = `agency`, `park_borough` = `borough`, `location` = `(longitude, latitude)`, State Plane X/Y) are dropped so downstream summaries focus on informative attributes.
2. **Placeholder strings -> `NaN`**: Strings such as `"Unspecified"`, `"N/A"`, `"NA"`, `"NONE"`, and `"NULL"` disguise missingness in the raw CSV (for example, 165 `"Unspecified"` boroughs and >950 `"N/A"` descriptors). Converting them to `NaN` makes missing-value metrics honest.
   - * deliberate exception*: `open_data_channel_type = "UNKNOWN"` and `status = "Unspecified"` are documented source categories in NYC's intake schema rather than blank text fields, so we preserve them as explicit category labels.
3. **Category standardisation**: `location_type` had 102 raw spellings (`"Street"`, `"Sidewalk"`, `"Street/Sidewalk"`, `"Comercial"`, `"Residential Building/House"`, `"3+ Family Apt. Building"`). Mapping synonymous spellings reduced distinct categories from **102 to 81** while preserving uncommon valid places (`"SUBWAY"`, `"SCHOOL"`, `"HIGHWAY"`).
4. **Geographic & ZIP bounds**: ZIP codes take the 5-digit prefix (`11205-1234` -> `11205`) and must fall in NYC's range `10000–11697`; coordinates must lie inside `(40.49..40.92, -74.27..-73.68)`. Out-of-box values (such as `(0, 0)`) become `NaN` rather than corrupting distance calculations.
5. **Two-level deduplication**:
   - Exact duplicate `unique_key` rows (`0` found in our 7-day pull, tested in `tests/test_cleaning.py`).
   - Duplicate citizen submissions (`1,039` rows removed) sharing identical `(created_date, complaint_type, descriptor, normalised incident_address)` at the exact same second — caused by mobile/web retries or batch imports.
6. **Hard row rejections (`433` rows -> `data/cleaned/rejected_rows.csv`)**:
   - `271` rows had `status = "Closed"` with a missing `closed_date` (contradictory lifecycle state).
   - `162` rows (after deduplication) had `closed_date < created_date` (negative duration down to `-384 h`, caused by timezone/manual entry backdating). Rather than guessing what the timestamp meant, we quarantine them in `rejected_rows.csv` with an explicit `reject_reason`.
7. **Quality gate (`QUALITY_GATE_THRESHOLD = 0.90`)**: If fewer than 90% of raw rows pass all 10 row-level schema/range/order checks (`src/validation.py`), `run_part_a` aborts with exit code `1` and writes failure counts to `metrics.json` before overwriting cleaned outputs.

### 3. What We Explicitly Chose NOT to Fix (and Why)
1. **Exact-midnight `closed_date` timestamps (`5.5%` of rows at `00:00:00`)**: Several agencies (notably HPD and DSNY) close batches of tickets via nightly scripts stamped `00:00:00`. Replacing those timestamps or adding random jitter would fabricate precision we do not have; instead we measure and report `closed_at_exact_midnight_pct` in `metrics.json`.
2. **Long-tail resolution outliers (`2,828` rows > 90 days, up to ~33,000 hours)**: Tree-planting (`DPR`), restaurant inspections (`DOHMH`), and building-code cases (`DOB`) genuinely take months or years. Deleting or winsorizing them in the cleaned dataset would erase real municipal backlogs! Instead, we keep them, add `is_resolution_outlier = True` (`> 2,160 h`), and report **medians** and **90th percentiles** rather than easily distorted means.
3. **Missing `location_type` (`11.9%`) and `city` (`4.9%`) in `nyc311_clean.csv`**: Guessing a location type in Part A would mix imputed guesses with observed facts in descriptive charts. Imputation is deferred to Part B's `ColumnTransformer` (`SimpleImputer`), fitted strictly on training folds.
4. **2020 Census population denominator in SQLite (`q1_requests_per_10k_by_borough.sql`)**: Borough populations shift slightly between 2020 and 2023, and Manhattan's daytime commuter/tourist population exceeds its night-time resident count, inflating per-resident request rates in business districts.

---

## Part B — Model Card: `closure_pipeline.joblib`

### 1. Model Details & Intended Use
- **Model type**: Regularised Logistic Regression (`solver="saga"`, `C=1.0`) inside a single scikit-learn `Pipeline` (`RequestFeatureBuilder` -> `ColumnTransformer` -> `LogisticRegression`), selected over tuned `HistGradientBoostingClassifier`, `RandomForestClassifier`, and `DummyClassifier` by 5-fold day-grouped cross-validation ROC-AUC (`0.9610` CV / `0.9629` held-out test).
- **Prediction target**: `closed_within_24h` (`1` = request closes within 24 hours of creation; `0` = takes >24 hours or remains open).
- **Intended users & workflow**:
  1. *Citizen 311 portal*: Show a transparent expectation banner when a resident submits a request (e.g., *"Requests of this type typically take more than 24 hours"* vs *"Usually handled within 24 hours"*).
  2. *Agency intake supervisors*: Flag incoming tickets unlikely to meet a 24-hour turnaround so multi-day inspection queues can be staffed proactively.
- **Out-of-scope / prohibited uses**: Must **not** be used for emergency (911) dispatch prioritisation, punitive staff evaluation, or starving low-probability neighbourhoods of municipal services.

### 2. Assumptions & Design Choices Preventing Leakage / Drift
1. **Strict creation-time feature contract (`REQUIRED_INPUT_COLUMNS`)**: Post-submission fields (`closed_date`, `resolution_hours`, `is_resolution_outlier`, `status`, `resolution_description`, `resolution_action_updated_date`, `due_date`) and sequential IDs (`unique_key`) are blocked by `select_feature_inputs()`.
2. **Keeping still-open 2023 tickets as `closed_within_24h = 0`**: The 1,004 requests from 2023 that were still `In Progress`/`Open` when pulled in 2026 have been open for >3 years. Dropping them would induce **survivorship bias**, making slow agencies (`EDC` 22.4% open, `DCWP` 19.8% open, `DPR` 7.9% open) look artificially faster.
3. **Omitting raw `created_month` to prevent temporal extrapolation**: Because training covers Jan–Jul (months 1–7) while evaluation covers Aug, Oct, and Dec (months 8–12), feeding raw numeric `month` into a linear model caused severe extrapolation drift (mean predicted probability jumped to `0.97` on December data, dropping F1 to `0.70`). Restricting time features to generalisable `created_hour`, cyclical `hour_sin`/`hour_cos`, and `day_of_week`/`is_weekend` restored calibrated probabilities (`0.514` predicted vs `0.533` actual on unseen December data; ROC-AUC `0.9436`, F1 `0.8629`).

### 3. Quantitative Performance & Subgroup Limitations
- **Overall held-out test set (`n = 21,287`, Aug & Oct 2023)**: ROC-AUC = **0.9629**, PR-AUC = **0.9708**, F1 = **0.8935**, Precision = **0.9201**, Recall = **0.8685**, Brier loss = **0.0733**.
- **Unseen December day (`n = 300`, `2023-12-12`)**: ROC-AUC = **0.9436**, F1 = **0.8629**.
- **Known limitations & subgroup behaviour (`outputs/reports/subgroup_performance.csv`)**:
  - *Within-agency discrimination is much harder than across-agency discrimination*: Permutation importance shows `agency` alone accounts for a `0.305` ROC-AUC drop, followed by `complaint_type` (`0.028`) and `descriptor` (`0.014`). Within `NYPD` (99.9% closed <=24h), the rare 0.1% of tickets taking ~30 hours cannot be distinguished from creation-time fields alone (precinct queue load and officer availability are unobserved). Conversely, within `HPD` (only 7.0% closed <=24h), same-day administrative closures look identical at intake to multi-day apartment inspections (`recall = 0.014` at threshold 0.50, though within-HPD `ROC-AUC = 0.773`).
  - *Staten Island recall is slightly lower (`0.787` vs `0.854–0.895` in other boroughs)* due to smaller training volume (4% of citywide tickets) and higher share of infrastructure/tree/sanitation requests.
  - *Seasonal shift*: Test accuracy/F1 is higher on summer `2023-08-17` (`F1 = 0.913`) than autumn `2023-10-03` (`F1 = 0.876`), when heating-season complaints surge.

### 4. Operational Risks & Mitigations
1. **"Closed" != "Problem Solved" (Label validity risk)**: In 311 logs, NYPD closing a noise or illegal-parking ticket in 45 minutes can record *"observed no evidence of the violation at that time"*. Users must be told the model predicts **administrative ticket closure**, not guaranteed physical repair.
2. **Concept drift from policy or seasonal changes**: New complaint categories or agency routing rules appear over time (`OneHotEncoder(handle_unknown="infrequent_if_exist")` prevents runtime crashes, but model weights should be retrained quarterly on rolling 12-month windows).
3. **Feedback loops**: If dispatchers deprioritise tickets predicted to miss 24h, the prediction becomes a self-fulfilling prophecy. Predictions should trigger *extra* capacity planning, never automatic neglect.
