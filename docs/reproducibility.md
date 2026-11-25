# Reproducibility Guide

> This file preserves the research_v2 reproduction contract and its published snapshot. For the research_v3 primary temporal protocol and the separate secondary random nested-CV benchmark, see `docs/temporal_validation_research_v3.md`. Running research_v3 does not write to or replace `results/research_v2/`.

This document describes how to reproduce the research_v2 SECOM experiments from raw data. It also separates the formal research pipeline from the legacy Streamlit demo.

The actual isolated-environment commands and observed results from 2026-07-14
are recorded in `docs/clean_machine_verification_2026-07-14.md`.

## Scope

The formal research target is:

```text
Leakage-safe, cost-sensitive fail ranking for highly imbalanced semiconductor yield prediction on the public SECOM dataset
```

The research_v2 output directory is:

```text
results/research_v2/
```

The manuscript's formal results now come from research v3 (`results/research_v3/temporal_formal/` as primary and `results/research_v3/formal/` as secondary); research_v2 is kept as a historical snapshot.

The Streamlit app is a demo that currently loads a legacy PyCaret artifact from `output/`. It is not the source of the manuscript results.

## Environment

Supported environment:

- CPython 3.9.x only (`.python-version` is `3.9`)
- Formal research and CI dependencies from the complete transitive hashed lock
- XGBoost, LightGBM, CatBoost, SHAP, and imbalanced-learn are part of that lock

Create and activate a clean Python 3.9 virtual environment, then install without
changing the resolver result:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r requirements-lock.txt
```

Do not use `requirements.txt` for formal research. Dependency roles are:

- `requirements-research.txt`: human-maintained direct research runtime inputs
- `requirements-dev.txt`: research plus pytest/flake8; input to lock generation
- `requirements-lock.txt`: 45 resolved packages with hashes; clean-machine/CI authority
- `requirements-legacy.txt`: legacy Streamlit/PyCaret demo only
- `requirements.txt`: compatibility indirection for legacy Streamlit hosting

The lock was generated under Python 3.9 with pip-tools 7.4.1:

```powershell
pip-compile requirements-dev.txt --generate-hashes --output-file=requirements-lock.txt --resolver=backtracking --no-emit-index-url --no-emit-trusted-host --allow-unsafe --strip-extras
```

## Raw Data Inputs

The research pipeline starts from:

```text
data/secom_features.txt
data/secom_labels.txt
```

Source and integrity metadata are recorded in `data/secom_metadata.yaml`:

- UCI dataset ID 179
- DOI `10.24432/C54305`
- CC BY 4.0 dataset license and attribution
- local download date `2026-01-28`, reconstructed from preserved file timestamps
- repository import date and verification date
- byte counts and SHA-256 for both raw files

Verify before running:

```powershell
python scripts/verify_secom_data.py
```

Formal configs set `verify_sha256: true`, so each runner repeats this check
before loading any raw values.

Expected dataset characteristics after loading:

- 1567 samples
- 590 raw anonymous sensor features
- 41951 missing feature values
- 1463 pass samples
- 104 fail samples
- fail rate approximately 6.64%

The legacy file `data/secom_processed.csv` is retained for older scripts and demo workflows. It is not the primary research_v2 input because it may contain full-dataset preprocessing.

## Configuration

The published research v2 configuration file is:

```text
config_research_v2.yaml
```

Important defaults:

- Data source: `raw_secom`
- Split: 60% train, 20% validation, 20% test
- Seeds: 10 repeated stratified splits
- Feature selection: `SelectKBest`, `k = 80`
- Default cost: `Cost = 100 * FN + 5 * FP`
- Threshold sweep: 0.05 to 0.95 by 0.05
- Cost ratios: `100:5`, `50:5`, `20:5`, `10:5`, `5:5`
- Models: logistic regression, random forest, XGBoost, LightGBM, CatBoost, balanced random forest, EasyEnsemble, isolation forest
- Imbalance strategies: no resampling, SMOTE, ADASYN, class weighting

## Leakage-Safe Procedure

For each seed:

1. Load raw SECOM features and labels.
2. Convert labels to `Pass = 0` and `Fail = 1`.
3. Create stratified train/validation/test splits.
4. Fit all-null filtering on train only.
5. Fit zero-variance filtering on train only.
6. Fit median imputation on train only.
7. Fit feature selection on train only.
8. Fit scaling on train only.
9. Transform validation and test using train-fitted objects.
10. Apply resampling only to the training split.
11. Fit each model on the training split.
12. Select threshold on validation data only under the configured cost matrix.
13. Report final metrics on the held-out test split.

## Main Commands

Run the full research v2 experiment into a new directory (completed runs are
never overwritten):

```powershell
python run_research_v2.py --results-dir results/research_v2_rerun
```

Run a quick smoke test:

```powershell
python run_research_v2.py --smoke-test --results-dir results/research_v2_smoke_local
```

Run a smaller controlled subset:

```powershell
python run_research_v2.py --max-seeds 2 --models random_forest,logistic_regression --sampling-methods no_resampling,class_weight --results-dir results/research_v2_subset
```

Run research_v2 SHAP analysis:

```powershell
python run_shap_analysis.py
```

Important: SHAP should be treated as formal manuscript evidence only if the expected SHAP artifacts are present in `results/research_v2/` and were generated from the current configuration.

Export one reproducible research model artifact after a completed full run:

```powershell
python export_research_model.py
```

The export writes:

```text
output/research_v2_best_model.joblib
```

This artifact contains the train-fitted preprocessor, fitted model, validation-selected threshold, feature names, and metadata. It is a research artifact, not a fab-validated deployment model.

## Expected Full Outputs

After `python run_research_v2.py`, expect the research tables plus these
reproducibility artifacts:

- `resolved_config.yaml`
- `run_metadata.csv`
- `run_provenance.json`
- `output_manifest.json`

The provenance JSON records git SHA/dirty state, resolved config SHA-256,
verified raw-data SHA-256, CPython executable/version, every installed package,
OS/CPU details, UTC start/end, and elapsed runtime. The manifest covers every
output except itself and records byte size plus SHA-256.

The research v2 result tables include:

- `dataset_summary.csv`
- `dataset_splits.csv`
- `experiment_results.csv`
- `experiment_status.csv`
- `best_model_summary.csv`
- `top20_model_summary.csv`
- `metric_ci_summary.csv`
- `paired_comparisons.csv`
- `ablation_results.csv`
- `cost_sensitivity.csv`
- `cost_sensitivity_by_seed.csv`
- `calibration_summary.csv`
- `calibration_curve.csv`
- `threshold_sweep.csv`
- `cumulative_gain_curves.csv`
- `cumulative_gain_curve_best.png`

Validate schema, provenance, and every output checksum:

```powershell
python scripts/validate_research_outputs.py --results-dir results/research_v2_rerun --protocol research_v2_repeated_holdout
```

Expected high-level checks for the current full run:

- `experiment_status.csv` has 320 successful rows.
- `best_model_summary.csv` ranks `random_forest + class_weight` first under default mean test cost.
- `dataset_summary.csv` reports 1567 rows and 104 fails.
- `metric_ci_summary.csv` includes confidence intervals for the selected model and baseline models.
- `paired_comparisons.csv` includes paired Wilcoxon comparisons against random forest and logistic regression no-resampling baselines.

## Research v2 Historical Snapshot

From the existing `results/research_v2/` run. The "best" configuration below was
chosen by mean **test** cost across 32 model/strategy combinations, so its recall
and cost are optimistically biased and are not an estimate of expected
performance. Five of its ten seeds selected the lowest grid threshold (0.05).

- Best default-cost configuration: `random_forest + class_weight`
- Mean selected threshold: 0.075
- Mean recall: 0.790
- Mean precision: 0.109
- Mean PR-AUC: 0.177
- Mean ROC-AUC: 0.725
- Mean cost score: 1156.0
- Mean recall at top 20% risk: 0.448

These results are repeated-split benchmark results, not external validation.

## Tests and Style Checks

Run tests:

```powershell
pytest tests/ -q
```

Optional style check:

```powershell
flake8 experiments --count --statistics
```

Do not perform large unrelated refactors only to satisfy lint in legacy scripts. Record legacy lint debt separately unless it affects the research pipeline.

## Streamlit Demo

Run the demo app:

```powershell
streamlit run app.py
```

The app loads:

```text
output/final_yield_prediction_model.pkl
```

This is a legacy PyCaret model. It is not automatically the same as the research_v2 best model. The app's `reports/` figures are also legacy artifacts unless explicitly regenerated from the research_v2 workflow.

## Interpretation Limits

- SECOM has only 104 failed samples.
- Sensor names are anonymous.
- Repeated random splits are not a substitute for fab-specific external validation.
- Cost ratios are illustrative and require manufacturing approval before operational use.
- SHAP is diagnostic association only, not causal proof.
- This repository should be framed as a reproducible benchmark workflow, not a production release system.
