# NYC 311 Reproducible Data Quality Pipeline, Tabular ML Baseline & Systems Exploration

**Author**: Anas Ahmad | **Roll No**: `23pwbcs0980` | **Date**: 6 December 2026

End-to-end data engineering, tabular machine learning, and systems exploration built on operational **New York City 311 Service Requests** data:
- **Part A (+ Bonus Quality Gate)**: Reproducible ingestion, raw schema profiling, unit-tested cleaning & row-level validation, configurable quality gate, vectorised NumPy/Pandas summaries, SQLite census-normalised join, before/after data-quality report, and 5 saved figures.
- **Part B (+ Bonus `predict.py` CLI)**: Leakage-free temporal split (`< 2023-08-01`), single-object scikit-learn `Pipeline` (`RequestFeatureBuilder` -> `ColumnTransformer` -> estimator), 5-fold day-grouped cross-validation & hyperparameter tuning across a baseline + 3 models, permutation importance, subgroup & error analysis, and CLI scoring on unseen December 2023 requests.
- **Part C (+ Bonus Tiny Feed Ranker)**: SQLite social-feed query-plan & latency benchmark (`4,163×` index speedup) + recency/likes feed ranker with TTL cache (`src/feed_experiment.py`), working GitHub Actions CI + PR template + `CODEOWNERS`, system design glossary & replication trade-off analysis, and a 1-page City 311 Intake & Triage design document.

---

## Dataset Citation & Licence

- **Dataset**: *311 Service Requests from 2010 to Present* — City of New York, Office of Technology and Innovation (OTI)
- **Portal URL**: https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9
- **API Endpoint**: `https://data.cityofnewyork.us/resource/erm2-nwe9.csv` (Socrata SODA API)
- **Lookup Table (for SQL Join)**: 2020 US Decennial Census borough populations (`data/raw/borough_population_2020.csv`)
- **Licence**: [NYC Open Data Terms of Use](https://opendata.cityofnewyork.us/overview/#termsofuse) — public-sector open data permitted for educational, research, and commercial use with attribution
- **Access Date**: 6 December 2026
- **Sample Size**: **64,281 raw rows × 44 API columns** across 7 fixed 2023 days (`2023-01-09`, `2023-02-25`, `2023-04-05`, `2023-05-21`, `2023-07-07`, `2023-08-17`, `2023-10-03`) committed as untouched `.csv.gz` snapshots in `data/raw/`, plus **300 unseen rows** from `2023-12-12` in `data/new/`. See [`docs/dataset_proposal.md`](docs/dataset_proposal.md) and [`docs/schema.md`](docs/schema.md).

---

## Repository Layout

```text
.
├── README.md                          # Setup, run commands, findings & disclosures
├── requirements.txt                   # Pinned Python 3.12 dependencies
├── pytest.ini                         # Pytest configuration
├── data/
│   ├── raw/                           # Untouched daily .csv.gz pulls + census lookup
│   ├── cleaned/                       # Pipeline outputs (nyc311_clean.csv, SQLite DB, rejected_rows.csv)
│   └── new/                           # Unseen 2023-12-12 requests + held-aside labels for predict.py
├── src/
│   ├── config.py                      # Central paths, domain bounds, thresholds & split cutoff
│   ├── download_data.py               # Reproducible SODA API downloader (with retry/backoff)
│   ├── load.py                        # Raw text-mode loader (preserves raw strings for auditing)
│   ├── schema.py                      # Profiles raw files -> docs/schema.md
│   ├── cleaning.py                    # Pure, non-mutating cleaning functions
│   ├── validation.py                  # Row-level rules, loud post-clean check & quality gate
│   ├── analysis.py                    # Vectorised NumPy haversine/percentiles & Pandas summaries
│   ├── sql_analysis.py                # Builds SQLite DB & executes sql/q*.sql
│   ├── visualize.py                   # Part A figures (fig1–fig5) + captions
│   ├── quality_report.py              # Before/after metrics -> metrics.json & data_quality_report.md
│   ├── make_corrupt_copy.py           # Injects 20% faults into a temp copy for quality-gate demo
│   ├── run_part_a.py                  # End-to-end Part A CLI orchestrator
│   ├── features.py                    # Leakage guard, RequestFeatureBuilder & ColumnTransformer
│   ├── ml_evaluate.py                 # Metrics, subgroup audit, error examples & Part B plots
│   ├── run_part_b.py                  # End-to-end Part B training, CV comparison & model export
│   ├── predict.py                     # Part B Bonus CLI: validates & scores unseen CSV rows
│   └── feed_experiment.py             # Part C1 + Bonus: SQLite feed index benchmark & ranker
├── notebooks/
│   └── 01_exploration.ipynb           # Interactive scratchpad (all deliverables saved via src/)
├── tests/                             # 37 unit tests covering cleaning, validation, analysis, ML & C1
├── outputs/
│   ├── figures/                       # Saved PNG visualisations (fig1–fig8) + captions.md
│   └── reports/                       # Data-quality report, metrics.json, SQL & ML comparison tables
├── models/
│   └── closure_pipeline.joblib        # Fitted single-object scikit-learn Pipeline
├── sql/                               # SQLite queries for Part A (q1, q2) and Part C1
├── docs/
│   ├── dataset_proposal.md            # Checkpoint 0 dataset proposal
│   ├── schema.md                      # Raw 45-column schema & missingness profile
│   ├── assumptions.md                 # Cleaning decisions, unfixed quirks, limitations & Model Card
│   ├── exploration.md                 # Part C1–C4 write-ups, glossary, trade-off & citations
│   └── c4_design_doc_311_triage.md    # Part C4 one-page City 311 system design document
└── .github/
    ├── workflows/ci.yml               # Part C2 GitHub Actions workflow (header check, ruff, pytest)
    ├── pull_request_template.md       # Part C2 PR template + author & reviewer checklists
    └── CODEOWNERS                     # Part C2 path-based review ownership rules
```

---

## Reproducible Setup & End-to-End Run Instructions (Fresh Clone)

Tested on Python 3.12 (`macOS` and `Ubuntu` GitHub Actions runner). Because the raw `.csv.gz` snapshots are included in `data/raw/`, **every step below runs offline from a fresh clone** without needing API keys.

### 1. Clone & Install Pinned Dependencies
```bash
git clone https://github.com/AnasAhmad0980/PSEB_AI_Engineering2.git
cd PSEB_AI_Engineering2

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional — re-pull raw files from the NYC Open Data API if `data/raw/` is absent)*:
```bash
python -m src.download_data
```

### 2. Run Linter & Unit Tests (37 Tests)
```bash
ruff check src tests
pytest -v
```

### 3. Run Part A — Data Quality, Summaries, SQLite & Figures
```bash
python -m src.schema               # regenerates docs/schema.md & outputs/reports/raw_profile.csv
python -m src.run_part_a           # cleans, validates, builds SQLite DB, saves 7 CSVs + 5 figures
```

### 4. Run Part A Bonus — Quality Gate Failure Demo on Corrupted Copy
Creates a temporary corrupted copy under `data/tmp/corrupted/` (`data/raw/` is never touched) with 20% injected faults, then shows the pipeline halting with exit code `1` when validation drops to `79.57% < 90%`:
```bash
python -m src.make_corrupt_copy --fraction 0.20
python -m src.run_part_a --raw-dir data/tmp/corrupted --metrics-file outputs/reports/metrics_corrupted.json
# Expected: exits with code 1 ("QUALITY GATE FAILED: only 79.6% of raw rows passed validation")
```

### 5. Run Part B — Temporal Split, Model Comparison & Error Analysis
```bash
python -m src.run_part_b
```
Outputs `models/closure_pipeline.joblib`, `outputs/reports/model_comparison.csv`, `outputs/reports/ml_report.md`, `outputs/reports/subgroup_performance.csv`, `outputs/reports/error_analysis_examples.csv`, `outputs/reports/permutation_importance.csv`, and `outputs/figures/fig6`–`fig8`.

### 6. Run Part B Bonus — Score Unseen Rows with `predict.py`
```bash
# Score 300 unseen requests from 2023-12-12 (and verify against held-aside labels):
python src/predict.py data/new/unseen_requests.csv \
    --output outputs/reports/unseen_predictions.csv \
    --labels data/new/unseen_labels.csv
```

### 7. Run Part C1 (+ Bonus) — Social Feed Index Benchmark & Tiny Feed Ranker
```bash
python -m src.feed_experiment
```
Outputs `outputs/reports/c1_feed_experiment.md`, `outputs/reports/c1_feed_timings.json`, and `outputs/reports/c1_top10_ranked_feed.csv`.

---

## Summary of Key Findings

### Part A — Data Quality & Operational Insights
- **Before vs After Quality (`outputs/reports/data_quality_report.md`)**: Out of **64,281** raw rows, the pipeline removed **1,039** same-second duplicate submissions and quarantined **433** impossible records (`271` marked `Closed` without `closed_date`, `162` where `closed_date < created_date`) into `data/cleaned/rejected_rows.csv`, leaving **62,809** cleaned rows with a **100.0% post-cleaning validation pass rate** (up from **99.46%** raw). Category normalisation consolidated `location_type` from **102 to 81** spellings while exposing hidden `"Unspecified"`/`"N/A"` placeholders as true `NaN`s.
- **SQLite Join (`sql/q1_requests_per_10k_by_borough.sql` -> `outputs/reports/sql_results.md`)**: Raw request volume makes **Brooklyn** look highest (`19,552` requests), but joining against 2020 Census population reveals **the Bronx** files the most requests per resident (**85.86 per 10,000 residents**, followed by Manhattan at `76.01`, Brooklyn at `71.46`, Queens at `62.50`, and Staten Island at `51.20`).
- **Part A Visualisations (`outputs/figures/`)**:
  1. ![Median resolution by agency](outputs/figures/fig1_median_resolution_by_agency.png)  
     *`fig1_median_resolution_by_agency.png`: NYPD requests close in a median of 0.8 h while TLC takes 1,395 h, so the responsible agency is the strongest single driver of how fast a request is closed.*
  2. ![Resolution time distribution](outputs/figures/fig2_resolution_time_distribution.png)  
     *`fig2_resolution_time_distribution.png`: Resolution time is extremely right-skewed and bimodal: 57% of closed requests close within 24 h, but a long tail runs for weeks or months.*
  3. ![Requests by hour and channel](outputs/figures/fig3_requests_by_hour_and_channel.png)  
     *`fig3_requests_by_hour_and_channel.png`: Phone requests peak in the late morning (10:00–13:00) and fade in the evening, while online and mobile requests climb again around 21:00–22:00, when night-time noise complaints are filed.*
  4. ![Missing values before and after](outputs/figures/fig4_missing_before_after.png)  
     *`fig4_missing_before_after.png`: Placeholders such as `'Unspecified'` hide missing descriptors and boroughs in the raw file; cleaning counts them honestly, while rejecting impossible rows lowers missing closed dates.*
  5. ![Requests per 10k residents](outputs/figures/fig5_requests_per_10k_by_borough.png)  
     *`fig5_requests_per_10k_by_borough.png`: After adjusting for population, the Bronx files the most requests per resident (86 per 10k), so raw counts alone would rank boroughs differently.*

### Part B — Tabular ML Baseline & Model Comparison (`outputs/reports/ml_report.md`)
- **Problem & Leakage Guard**: Predict `closed_within_24h` at ticket creation time using only creation-time inputs (`REQUIRED_INPUT_COLUMNS`), blocking outcome fields (`closed_date`, `resolution_hours`, `status`, `resolution_description`, `resolution_action_updated_date`, `due_date`, `is_resolution_outlier`) and sequential IDs (`unique_key`).
- **Time-Based Split (`< 2023-08-01`)**: **41,522** training rows (Jan–Jul) vs **21,287** future test rows (Aug & Oct), with 5-fold leave-one-day-out `GroupKFold` CV on training days.
- **Model Comparison (Held-Out Future Test Set)**:

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | Brier Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` *(selected)* | **0.9610** | **0.9629** | **0.9708** | **0.8935** | 0.9201 | 0.8685 | **0.0733** |
| `hist_gradient_boosting` *(tuned)* | 0.9588 | 0.9581 | 0.9681 | 0.8873 | 0.9100 | 0.8657 | 0.0811 |
| `random_forest` | 0.9586 | 0.9592 | 0.9689 | 0.8850 | 0.9409 | 0.8353 | 0.0799 |
| `dummy_most_frequent` *(baseline)* | 0.5000 | 0.5000 | 0.5229 | 0.6867 | 0.5229 | 1.0000 | 0.4771 |

- **Feature Importance & Unseen Inference**: Permutation importance (`fig8_permutation_importance.png`) confirms **`agency` (`-0.305` AUC)**, **`complaint_type` (`-0.028`)**, and **`descriptor` (`-0.014`)** dominate predictions, matching operational reality (patrol dispatch vs scheduled building/tree/taxi inspections). Scoring the completely unseen `2023-12-12` file (`300` rows) via `predict.py` achieves **ROC-AUC = 0.9436** and **F1 = 0.8629**.
- **Part B Visualisations**:
  - ![ROC and PR curves](outputs/figures/fig6_model_roc_pr_curves.png)
  - ![Confusion matrix](outputs/figures/fig7_confusion_matrix_best_model.png)
  - ![Permutation importance](outputs/figures/fig8_permutation_importance.png)

### Part C — Systems Exploration (`docs/exploration.md`)
- **C1 (+ Bonus)**: Composite indexes `(follower_id, followee_id)` and `(author_id, created_ts DESC)` cut feed query latency from **421.29 ms to 0.10 ms (`4,163×` faster)**; the two-stage recency/likes ranker improved **17.3×** with indexes and another **88.5×** (`0.0215 ms`) with a 30-second read-through cache ([`outputs/reports/c1_feed_experiment.md`](outputs/reports/c1_feed_experiment.md)).
- **C2**: Working GitHub Actions workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), PR checklist ([`.github/pull_request_template.md`](.github/pull_request_template.md)), and [`.github/CODEOWNERS`](.github/CODEOWNERS).
- **C3 & C4**: 10-term system design glossary + replication consistency/availability trade-off in [`docs/exploration.md`](docs/exploration.md), plus a step-by-step 1-page architecture doc in [`docs/c4_design_doc_311_triage.md`](docs/c4_design_doc_311_triage.md).

---

## Tools & AI Assistance Disclosure (Academic Integrity Policy)

In accordance with the assignment AI & academic integrity policy:
- **Software & Libraries**: Python 3.12, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`, `sqlite3`, `requests`, `pytest`, `ruff`, and Git/GitHub Actions.
- **AI Assistance Disclosure**: AI coding assistants (Anthropic Claude / Google Gemini via Antigravity IDE) were used during development to help structure boilerplate pipeline scripts, debug a `pandas.NA` vs `numpy.nan` `SimpleImputer` compatibility error and a linear calendar-month extrapolation bug, and format Markdown tables. Every cleaning rule, validation threshold, split choice, metric selection, SQL query, and system-design trade-off was verified against actual outputs and can be explained line-by-line during the TA walkthrough.
