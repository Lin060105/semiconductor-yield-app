# 資料流程與研究 Pipeline

本文件說明本專案目前應採用的正式研究流程，以及它和 legacy Streamlit demo 的差異。

## 正式研究流程

正式研究 pipeline 從 raw SECOM 檔案開始：

```text
data/secom_features.txt
data/secom_labels.txt
```

流程重點是先切分資料，再 fit preprocessing，以避免資料洩漏。

```mermaid
flowchart TD
    A["Raw SECOM feature file\n590 anonymous sensor columns"] --> B["Raw label file\npass/fail label and timestamp"]
    B --> C["Load and align samples"]
    C --> D["Convert labels\nPass = 0, Fail = 1"]
    D --> E["Stratified split per seed\n60% train / 20% validation / 20% test"]
    E --> F["Fit preprocessing on train only\nall-null filter, zero-variance filter, median imputation, feature selection, scaling"]
    F --> G["Transform validation and test\nusing train-fitted objects"]
    G --> H["Train-only imbalance handling\nno resampling, SMOTE, ADASYN, class weighting"]
    H --> I["Fit benchmark models"]
    I --> J["Select threshold on validation only\nCost = 100 * FN + 5 * FP"]
    J --> K["Report held-out test metrics\nrecall, FNR, PR-AUC, ROC-AUC, cost, ranking, calibration"]
    K --> L["Write results/research_v2 artifacts"]
```

## 主要輸出

正式輸出位於：

```text
results/research_v2/
```

重要檔案包含：

- `dataset_summary.csv`
- `dataset_splits.csv`
- `experiment_results.csv`
- `best_model_summary.csv`
- `metric_ci_summary.csv`
- `paired_comparisons.csv`
- `ablation_results.csv`
- `cost_sensitivity.csv`
- `calibration_summary.csv`
- `threshold_sweep.csv`
- `cumulative_gain_curves.csv`

## Legacy Demo 流程

Streamlit app 位於：

```text
app.py
```

它目前載入：

```text
output/final_yield_prediction_model.pkl
```

這是 legacy PyCaret demo artifact，不等於 research_v2 最佳模型。`reports/` 內的圖表也多屬於舊 demo/report 流程，不應和 `results/research_v2/` 的正式研究結果混用。

## 維護原則

- manuscript 與 reproducibility 文件應以 `results/research_v2/` 為正式結果來源。
- `data/secom_processed.csv` 可保留給 demo 或舊腳本，但不應作為正式研究 pipeline 的主要輸入。
- SHAP 若要納入正式研究，需由 `run_shap_analysis.py` 重跑並將 artifact 寫入 `results/research_v2/`。
- 所有 preprocessing、resampling、threshold selection 的測試都應保護 leakage-safe 設計。
