# 正式研究版本控制清單

本清單只做納管決策，不代表已 stage 或 commit。Smoke、CI、重複輸出均可
由 raw data 重建，不應混入正式 snapshot。

## 應納入版本控制

### 執行環境與依賴

- `.python-version`
- `requirements-research.txt`
- `requirements-dev.txt`
- `requirements-lock.txt`
- `requirements-legacy.txt`
- `requirements.txt`（僅 legacy hosting compatibility）

正式研究固定 CPython 3.9.x，CI 只從 `requirements-lock.txt` 以
`--require-hashes` 安裝。Research lock 不得含 Streamlit 或 PyCaret。

### Raw data、來源與授權

- `data/secom_features.txt`
- `data/secom_labels.txt`
- `data/secom_metadata.yaml`
- `data/README.md`
- `.gitattributes`（兩個 raw 檔必須 `-text`，避免 checkout 改寫 line endings）

兩個 raw 檔已在 repository 中追蹤；metadata 提供 UCI dataset ID、DOI、
CC BY 4.0、下載日期依據、byte count 與 SHA-256。`data/secom_processed.csv`
只屬 legacy，不是正式研究輸入。由於舊 `.gitattributes` 曾把 `.txt` 強制
轉為 LF，更新 attributes 時必須連同兩個 raw 檔一起納管，確保 Git blob
保存和 UCI 官方 zip 相同的 CRLF bytes。

### Research v2

- `config_research_v2.yaml`
- `run_research_v2.py`
- `run_shap_analysis.py`
- `export_research_model.py`
- `experiments/data_pipeline.py`
- `experiments/research_runner.py`
- `experiments/metrics.py`
- `experiments/modeling.py`

建議保留一份精簡、可稽核的既有 v2 snapshot：

- `results/research_v2/dataset_summary.csv`
- `results/research_v2/dataset_splits.csv`
- `results/research_v2/experiment_status.csv`
- `results/research_v2/experiment_results.csv`
- `results/research_v2/best_model_summary.csv`
- `results/research_v2/metric_ci_summary.csv`
- `results/research_v2/paired_comparisons.csv`
- `results/research_v2/ablation_results.csv`
- `results/research_v2/cost_sensitivity.csv`
- `results/research_v2/calibration_summary.csv`
- `results/research_v2/paper_results_summary.md`
- `results/research_v2/run_metadata.csv`
- `results/research_v2/compact_snapshot_manifest.json`

既有 v2 snapshot 早於新 provenance contract；不得補寫成當年 run 的 git
state 或 package environment。`compact_snapshot_manifest.json` 只證明目前
精簡檔案的 checksums。下一次以新版 runner 完整重跑時，才由該次實際
產生的 `run_provenance.json` 與 `output_manifest.json` 取代此限制。

### Research v3

- `config.yaml`
- `config_temporal.yaml`
- `run_experiment.py`
- `run_temporal_experiment.py`
- `experiments/nested_protocol.py`
- `experiments/temporal_protocol.py`
- `experiments/operational_metrics.py`
- `experiments/statistical_inference.py`
- `experiments/temporal_drift.py`

正式 v3 run 完成並凍結後，建議只納入 `aggregate_metrics.csv`、
`statistical_inference.csv`、`run_metadata.csv`、`resolved_config.yaml`、
`run_provenance.json` 與一份只覆蓋納管檔案的 compact snapshot manifest。
逐列 prediction、inner trace、drift detail 與完整 sensitivity table 應作為
release artifact 保存，不必塞入 Git；若 manuscript 的特定 claim 必須靠
其中一檔稽核，再明確列為例外。

### 共用驗證、測試、CI 與文件

- `experiments/data_integrity.py`
- `experiments/reproducibility.py`
- `experiments/output_validation.py`
- `schemas/research-output-schema.yaml`
- `scripts/verify_secom_data.py`
- `scripts/validate_research_outputs.py`
- `scripts/create_compact_snapshot_manifest.py`
- `tests/test_experiments.py`
- `tests/test_nested_protocol.py`
- `tests/test_temporal_protocol.py`
- `tests/test_reproducibility.py`
- `.github/workflows/ci.yaml`
- `.gitattributes`
- `.gitignore`
- `README.md`
- `docs/manuscript_draft.md`
- `docs/reproducibility.md`
- `docs/temporal_validation_research_v3.md`
- 本文件與 `docs/clean_machine_verification_2026-07-14.md`

## 不應納入版本控制

- `research_v2_smoke/`
- `results/research_v2_smoke/`
- `results/research_v3/*smoke*/`
- `results/research_v3/ci_smoke/`
- 根目錄 `results/` 下與 `results/research_v2/` 重複的 legacy 輸出
- `catboost_info/`、cache、logs、model pickle/joblib
- 尚未依 `run_shap_analysis.py` 正式重跑的 exploratory SHAP outputs

這些路徑可以保留在本機；本次作業沒有刪除、stage 或 commit 任何檔案。
