# AGENTS.md

本文件供後續在此專案中工作的 AI 代理與開發者快速理解脈絡。請使用繁體中文維護本文件，並在修改程式或研究文件前先閱讀。

## 絕對遵守的檔案刪除限制

禁止批量刪除文件或目錄。

不要使用：

- `del /s`
- `rd /s`
- `rmdir /s`
- `Remove-Item -Recurse`
- `rm -rf`

需要刪除文件時，只能一次刪除一個明確路徑的文件。

正確示範：

```powershell
Remove-Item "C:\path\to\file.txt"
```

如果需要批量刪除文件，應停止操作，並請用戶手動刪除。

## 研究定位

- 專案名稱與定位：Semiconductor Yield Prediction Research Prototype。
- 核心研究題目：Leakage-safe, cost-sensitive fail ranking for highly imbalanced semiconductor yield prediction on the public SECOM dataset。
- 本專案不主張 production-ready、fab-ready、causal root cause diagnosis，也不主張提出新演算法。
- 主要貢獻應收斂為：嚴謹、可重現、成本敏感、避免資料洩漏的 SECOM fail-ranking benchmark workflow。
- 正式研究結果來源為 `results/research_v2/`。舊版 `reports/` 與 Streamlit demo artifact 只能作為展示或 legacy 參考。

## 專案概覽

- 主要資料：public SECOM dataset。
- 資料規模：1567 samples、104 fails、fail rate 約 6.64%。
- 原始特徵：本 pipeline 從 `data/secom_features.txt` 讀取 590 個匿名 sensor feature，從 `data/secom_labels.txt` 讀取 label 與 timestamp。
- 研究重點：在高度不平衡資料中，False Negative 代表可能的 fail escape，False Positive 代表 overkill 或額外檢查，因此評估需重視 recall、false-negative rate、cost score、PR-AUC、fail ranking recall 與 calibration。
- 解釋性定位：SHAP 僅能作為 model diagnostic association，不是 causal proof，也不能直接宣稱製程根因。

## 技術棧

- 正式研究固定支援 CPython 3.9.x
- Pandas、NumPy
- scikit-learn
- imbalanced-learn
- XGBoost、LightGBM、CatBoost
- SHAP
- Matplotlib
- Pytest
- Flake8
- Streamlit 與 PyCaret 僅用於 legacy demo app

正式研究與 CI 以完整 transitive hashed `requirements-lock.txt` 為準；
`requirements-research.txt` 與 `requirements-dev.txt` 是 lock inputs。
Streamlit/PyCaret 僅放在 `requirements-legacy.txt`，`requirements.txt` 只保留
legacy hosting compatibility。PyCaret、scikit-learn、imbalanced-learn 的
版本相容性很重要，不要隨意升級。

## 研究與 Demo 的界線

### 正式研究 pipeline

- v2 入口：`run_research_v2.py`
- v2 設定：`config_research_v2.yaml`
- v3 temporal 入口與設定：`run_temporal_experiment.py`、`config_temporal.yaml`
- v3 secondary nested-CV 入口與設定：`run_experiment.py`、`config.yaml`
- 模組：`experiments/`
- 輸出：`results/research_v2/`
- 特性：
  - 從 raw SECOM 檔案開始。
  - 先做 stratified train/validation/test split。
  - all-null filtering、zero-variance filtering、median imputation、feature selection、scaling 僅 fit 在 training split。
  - SMOTE、ADASYN、class weighting 僅作用在 training split。
  - threshold 僅用 validation split 選擇。
  - test split 只用於最終報告。

### Legacy Streamlit demo

- 入口：`app.py`
- 模型：`output/final_yield_prediction_model.pkl`
- 輔助：`utils.py`
- 圖表：主要讀取 `reports/`
- 注意：此 demo 載入的是 legacy PyCaret artifact，不等同於 research_v2 的最佳模型。除非明確執行 export 與驗證流程，不要把 app model 當作正式研究模型。

## 專案結構

```text
.
├── app.py                         # Legacy Streamlit demo
├── utils.py                       # Demo 推論 helper
├── run_research_v2.py             # Research v2 experiment entry point
├── run_experiment.py              # Research v3 secondary nested-CV entry point
├── run_temporal_experiment.py     # Research v3 primary temporal entry point
├── run_shap_analysis.py           # Research v2 SHAP analysis script
├── export_research_model.py       # Export one reproducible research artifact
├── config_research_v2.yaml        # Research v2 configuration
├── config.yaml                    # Research v3 secondary nested-CV configuration
├── config_temporal.yaml           # Research v3 temporal configuration
├── experiments/                   # Leakage-safe data, modeling, metrics, runner modules
├── data/                          # Raw and legacy processed SECOM data
├── results/research_v2/           # Formal research outputs
├── reports/                       # Legacy demo/report artifacts
├── docs/                          # Manuscript and reproducibility notes
├── tests/                         # Pytest suite
└── scripts/                       # Legacy PyCaret preprocessing/training/evaluation scripts
```

## 目前正式結果摘要

以 `results/research_v2/` 為準：

- 10 repeated stratified seeds。
- 8 model families × 4 imbalance strategies，共 320 successful runs。
- 預設成本矩陣：`Cost = 100 * FN + 5 * FP`。
- 最低 mean test cost 設定：`random_forest + class_weight`。
- 平均 selected threshold：0.075。
- 平均 recall：0.790。
- 平均 precision：0.109。
- 平均 PR-AUC：0.177。
- 平均 ROC-AUC：0.725。
- 平均 cost score：1156.0。
- 平均 recall at top 20% risk：0.448。

統計詮釋需保守：相對於 logistic regression baseline 的改善較有 paired statistical support；相對於 random forest no-resampling baseline，cost 與 recall 改善未達 p < 0.05，只有 ROC-AUC difference 在目前 10 seeds 下達顯著。

## 重要文件

- `README.md`：專案入口與研究定位。
- `docs/manuscript_draft.md`：英文研究稿草稿。
- `docs/reproducibility.md`：第三方重跑 pipeline 指南。
- `docs/related_work_matrix.md`：文獻矩陣與待補引用。
- `docs/publication_readiness_report_zh.md`：投稿成熟度評估。

## 測試與品質檢查

建議執行：

```powershell
pytest tests/ -q
flake8 experiments --count --statistics
```

不要因為 lint 而做大規模無關重構。若某些 legacy scripts 產生 lint warning，除非與當前研究目標直接相關，應先記錄而非重寫整個舊流程。

## 維護注意

- 文件若使用中文，請使用繁體中文。
- 不要捏造實驗結果、引用、DOI 或期刊名稱。
- 不要把 exploratory SHAP 或 legacy PyCaret report 寫成 research_v2 正式結果。
- 不要宣稱外部驗證、fab-ready deployment 或 causal root cause。
- 若要納入 SHAP，需先確認 `run_shap_analysis.py` 可重跑，且 artifact 寫入 `results/research_v2/` 後再更新 manuscript。
- 若改動 threshold、cost matrix、ranking metrics 或 preprocessing，務必補測試。
