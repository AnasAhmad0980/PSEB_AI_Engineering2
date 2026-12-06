## Summary of Changes
<!-- Explain WHAT changed and WHY in 2-4 sentences. Link any related issue or checkpoint. -->

## Affected Parts
- [ ] Part A — Data quality, schema, cleaning, validation, SQL or charts
- [ ] Part B — Feature engineering, split, model training, evaluation or `predict.py`
- [ ] Part C — Systems exploration, CI workflow or documentation

## How I Tested This Locally
<!-- Paste exact commands run from the repo root and their outcome. -->
```bash
pytest
ruff check src tests
```

## Author Self-Check
- [ ] Every new/edited `.py` file starts with `# Author: ... | Roll No: ... | Date: ...`
- [ ] Raw files under `data/raw/` were **not** modified
- [ ] New cleaning / validation / feature logic has unit tests in `tests/`
- [ ] No target leakage introduced into `REQUIRED_INPUT_COLUMNS` (`src/features.py`)
- [ ] `README.md`, `docs/schema.md` or `docs/assumptions.md` updated if behaviour changed

---

## Reviewer Checklist (for Teammate / TA Review)
- [ ] **Correctness & Edge Cases**: Does the code handle missing values (`NaN`/`NaT`), empty inputs, and unseen categories without silent wrong output?
- [ ] **Data Leakage & Split Discipline**: Are all statistics (imputers, scalers, encoders, hyperparameter searches) fitted strictly on training folds?
- [ ] **Reproducibility**: Can a fresh clone run this change deterministically (`RANDOM_STATE = 42`, pinned `requirements.txt`, no hardcoded machine paths)?
- [ ] **Readability & Naming**: Are function lengths, variable names, docstrings and SQL queries clear enough to explain line by line?
- [ ] **Tests & CI**: Do `ruff` and `pytest` pass in GitHub Actions, and do tests actually fail when the guarded bug is injected?
