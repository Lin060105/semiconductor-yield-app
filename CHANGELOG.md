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

### Changed
- CI now installs the hashed lock on Python 3.9, verifies raw data, lints
  `experiments/`, runs pytest, and runs and validates a nested-CV smoke run.
- `requirements.txt` only points to the legacy Streamlit/PyCaret set.
- The legacy demo and README no longer describe the app as production ready
  or as a root-cause tool.
- Raw SECOM files and research outputs are stored byte-for-byte (`-text`) so
  recorded checksums hold on a clean checkout.

### Removed
- Tracked PyCaret logs, CatBoost training traces, and notebook checkpoints
  (still available in history).

### Known limitations
- Under the primary temporal protocol, the selected procedure was not
  cheaper than the no-review baseline (effect +146.0 cost per 1,000 wafers,
  95% CI [-118.6, 474.6]).
- Both formal v3 runs recorded `git_dirty=true`; a clean-tag rerun is planned.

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