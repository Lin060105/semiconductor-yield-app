# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Research v3 (formal runs on 2026-07-14): primary expanding-window temporal
  protocol (`run_temporal_experiment.py`, `config_temporal.yaml`) and
  secondary random stratified nested CV (`run_experiment.py`, `config.yaml`),
  with operational cost metrics, drift reporting, pre-specified endpoints,
  dependence-aware inference, Holm-adjusted secondary endpoints, run
  provenance, and SHA-256 output manifests. Formal outputs are in
  `results/research_v3/temporal_formal/` and `results/research_v3/formal/`.
- Research v2 (formal run on 2026-06-29): leakage-safe repeated stratified
  holdout pipeline from the raw SECOM files (`run_research_v2.py`,
  `config_research_v2.yaml`); a compact, checksum-audited snapshot is kept in
  `results/research_v2/`.
- Hashed Python 3.9 dependency lock (`requirements-lock.txt`), raw-data
  metadata and SHA-256 verification, output schema validation, and an
  independent recomputation script for the v3 results.
- Manuscript draft, simulated review, independent audit, pre-specified
  exploratory analysis plan, and a draft Chinese project report in `docs/`.
- Clean-commit reruns of both research v3 protocols
  (`results/research_v3/temporal_formal_clean/`,
  `results/research_v3/formal_clean/`, `git_dirty=false`); every value
  reported in the manuscript was reproduced
  (`docs/clean_rerun_comparison_zh.md`).
- Leakage tests showing that changed future test labels and features cannot
  change the locked temporal or nested-CV selection, and that preprocessing
  is fit on training rows only (A1-A3 in `docs/independent_audit_zh.md`).
- Post hoc exploratory analyses E1-E4 (fixed model, calibration penalty,
  shuffled order, bootstrap block length) in
  `results/research_v3/exploratory_*`, summarized in
  `docs/exploratory_results_summary.md` and manuscript Section 5.6. They are
  labeled exploratory and do not change the primary result.
- A `platt_unpenalized` calibration method for `ScoreCalibrator`, used only
  by E2; the formal configurations still use the penalized `sigmoid` method.
- Verified references (`docs/references.bib`) and
  `scripts/audit_report_numbers.py`, which traces the numbers in the
  manuscript, the Chinese report, and the oral-presentation guide to the
  result CSVs.
- A survey of public second datasets with go/no-go rules fixed before any
  data was inspected (`docs/second_dataset_feasibility_zh.md`). The closest
  candidate has wafer-level labels but no wafer time order, so no second
  dataset was added; the manuscript Limitations record this.

### Changed
- CI now installs the hashed lock on Python 3.9, verifies raw data, lints
  `experiments/`, runs pytest, and runs and validates a nested-CV smoke run.
- CI runs on `ubuntu-24.04`: `ubuntu-latest` now resolves to Ubuntu 26.04,
  for which `actions/setup-python` provides no Python 3.9.
- Temporal inference orders rows with equal timestamps by `source_row_id`, so
  its results no longer depend on the input row order (A4).
- First-generation PyCaret scripts moved to `legacy/`.
- `docs/project_tutorial.md` rewritten as a research v3 oral-presentation
  guide.
- `requirements.txt` only points to the legacy Streamlit/PyCaret set.
- The legacy demo and README no longer describe the app as production ready
  or as a root-cause tool.
- Raw SECOM files and research outputs are stored byte-for-byte (`-text`) so
  recorded checksums hold on a clean checkout.

### Removed
- Tracked PyCaret logs, CatBoost training traces, and notebook checkpoints
  (still available in history).
- `step1.py`, which contained hard-coded results (still available in
  history).

### Fixed
- The Streamlit demo's SHAP tab raised `TypeError`: `st.image` was called
  with `use_container_width`, which streamlit 1.31.1 does not accept. It now
  uses `use_column_width`.
- The README demo badge pointed to a URL that no longer served the app.

### Known limitations
- Under the primary temporal protocol, the selected procedure was not
  cheaper than the no-review baseline (effect +146.0 cost per 1,000 wafers,
  95% CI [-118.6, 474.6]).
- Both formal v3 runs recorded `git_dirty=true`. Clean-commit reruns
  reproduced every value reported in the manuscript; the descriptive
  calibration intercept and slope were not reproducible bit for bit and are
  not reported.

## [1.0.0] - 2026-02-11
### Added
- **Docker Support**: Added `Dockerfile` for containerized deployment.
- **CI/CD**: Added `tests/` directory with `pytest` for automated testing.
- **Model Upgrade**: Integrated **CatBoost** classifier for better recall on imbalanced data.
  *(Note added 2026-11-26: the recorded comparison results do not support a
  recall improvement; `reports/model_comparison.csv` as committed in 0f5af2c
  shows CatBoost recall 0.0696 at PyCaret's default threshold.)*
- **Explainability**: Added **SHAP Summary Plot** tab in Streamlit app.
- **Documentation**: Added `docs/data_pipeline.md` with Mermaid diagram.
- **Metrics**: Added `reports/model_comparison.csv` to track RF, XGBoost, and CatBoost performance.

### Changed
- **UI Overhaul**: Updated `app.py` to use Streamlit Tabs layout (Prediction, Explainability, Performance).
- **Dependency Management**: Locked versions in `requirements.txt` to prevent PyCaret/Sklearn conflicts.
- **README**: Rewritten `README.md` with Docker instructions, Tech Stack, and Business Context.

### Fixed
- Fixed class imbalance issue using **SMOTE** in training pipeline.
- Resolved scikit-learn version compatibility issues with PyCaret 3.0.

## [0.1.0] - 2025-10-15
### Added
- Initial release of Semiconductor Yield Prediction App.
- Basic Random Forest model implementation.
- Simple Streamlit interface for single prediction.
- Data preprocessing script for SECOM dataset.