# Research v3 時序驗證與 operational utility

## 定位與協定分離

Research v3 的主要評估是 deployment-like temporal validation。它模擬每一個決策時點只能取得過去資料的限制，但仍然只是 public SECOM 單一資料集上的內部驗證，不代表外部驗證、fab-ready deployment 或因果根因分析。

兩種 v3 協定必須分開解讀：

- Primary：`run_temporal_experiment.py` 與 `config_temporal.yaml`，使用 expanding-window temporal validation。
- Secondary：`run_experiment.py` 與 `config.yaml`，保留 random stratified nested CV 作穩定性 benchmark。

兩者的 metrics 不會合併、pool 或寫成同一個結論。Research v2 的正式 artifact 仍位於 `results/research_v2/`，v3 runner 僅允許寫入 `results/research_v3/`，且偵測到既有完整輸出時會拒絕覆寫。

## Endpoint 與 claim hierarchy

每一個 protocol 只能在設定檔指定一個 primary endpoint：

- Temporal primary：`cost_per_1000_wafers`，比較 selected procedure 與 prevalence-only/no-review policy。
- Random nested-CV primary：`cost_per_sample`，比較 selected procedure 與預先指定的 logistic-regression baseline。

Primary endpoint 是唯一可承載 confirmatory claim 的 endpoint，但是否支持該 claim 仍以 confidence interval 與 raw p-value 為準，不能只看點估計。Secondary endpoints 是 exploratory inferential comparisons，作為同一 family 使用 Holm correction，並同時輸出 raw 與 adjusted p-values。其餘 endpoint 僅為 descriptive，不進行顯著性宣稱。Smoke run 只驗證程式與 artifact contract，所有數字均不得形成 confirmatory claim。

Temporal test rows 依時間排序，paired effect 使用 moving-block basic bootstrap CI 與對應的 centered-bootstrap two-sided p-value；同一 source row 若因重疊 test window 被評估多次，會先在 source-row 層級合併，不能當成 iid observations。Random nested-CV 的 paired fold difference 使用 corrected-resampled t interval/test，以 `1/n + mean(n_test/n_train)` 修正重疊 training sets；outer folds、repeated-holdout seeds 或其 metrics 不會被當成 iid observations。`aggregate_metrics.csv` 因此只提供明確標記的 descriptive summaries，正式推論寫入 `statistical_inference.csv`。

## Timestamp 與窗口

Raw loader 從 `data/secom_labels.txt` 以 `%d/%m/%Y %H:%M:%S` 解析 timestamp。Timestamp 只用於排序、窗口邊界、日期範圍與資料漂移脈絡，不會加入 590 個匿名 sensor features。

預設 expanding-window：

```text
window 0: past train -> later validation -> future test
window 1: larger past train -> later validation -> future test
...
```

所有邊界都會移到 timestamp group 的尾端，因此相同 timestamp 不會跨 train、validation 或 test。每個窗口在 `window_summary.csv` 記錄 segment、起訖時間、rows、fails、fail rate，以及相對 train 的 drift 摘要。

## Leakage 控制

每個窗口與候選設定均遵守以下順序：

1. 只從該窗口的 train 取得歷史資料。
2. 若候選需要 calibration，只在 train 內建立 stratified inner folds；每一列 raw calibration score 都由未看過該列的 fold model 產生。
3. 每個 inner fold 的 all-null/zero-variance filtering、median imputation、feature selection、scaling、resampling 與 model fitting 都只使用該 fold 的 fit portion。
4. Calibrator 只 fit 在完整的 training-only inner OOF raw scores；最終 base model 再用完整 train fit。
5. Candidate selection 與 threshold selection 只讀取 later validation。
6. 程序鎖定後才對 future test 產生預測與評估。

Test label 不會參與 preprocessing、feature selection、resampling、model fitting、calibration、candidate selection 或 threshold selection。

Calibration 與 threshold 不會在同一個小 validation set 上反覆調整：calibrator 使用 train-only inner OOF predictions，threshold 使用 later validation（random nested-CV 則使用 inner OOF candidate predictions）。Calibration 報告 Brier score、相對 training-prevalence-only baseline 的 Brier skill score、log loss、calibration intercept 與 calibration slope；baseline Brier/log loss 亦會同時輸出。

Threshold 預設不使用粗固定 grid，而是評估 validation score 的所有 unique decision breakpoints，另加一個高於 maximum score 的 no-positive sentinel。每次選擇均記錄 search method、candidate count、lower/upper boundary hit、tie count 與 deterministic tie-breaking rule。若改用 grid，step 必須不大於設定的 `max_step`。

`average_precision_score` 一律輸出為 `average_precision`（AP）。若輸出 `pr_auc`，它代表另外以 precision-recall curve 做 trapezoidal integration 的面積，兩者不得互換或共用名稱。

## Action-outcome utility

預設 operational cost 明確拆成：

```text
cost = escape_cost * FN
     + review_cost * (TP + FP)
     + overkill_cost * FP
```

- `escape_cost`：未檢出 fail 的代價。
- `review_cost`：執行 review 的代價，因此同時作用於 TP 與 FP。
- `overkill_cost`：pass wafer 被誤報後的額外代價，只作用於 FP。

Utility 以「完全不 review」作 baseline：

```text
utility_vs_no_review = no_review_escape_cost - operational_cost
```

主要輸出包括 cost/utility per 1,000 wafers、review rate、false alarms per detected fail、number needed to inspect，以及 top 5%、10%、20% 的 precision、recall 與 lift。

## Drift 與 sensitivity

`feature_drift.csv` 對每個窗口的 validation/test 相對 train 計算：

- train 與 comparison missing rate 及其差值；
- raw-feature standardized mean difference；
- population stability index（包含 missing bin）。

`capacity_utility_curve.csv` 與 PNG 顯示不同 nominal review capacity 下，相對 no-review baseline 的 utility。`sensitivity_analysis.csv` 同時展開：

- assumed prevalence；
- escape/review/overkill cost scenario；
- review capacity。

這是條件式情境分析，不是實際 fab economics 的估計。`cost_threshold_sensitivity.csv` 會針對每個 cost scenario，重新在該窗口 validation 選 threshold，再將鎖定 threshold 套到 future test。

## 執行方式

所有 v3 runner 固定使用 CPython 3.9.x，並先從 hashed lock 安裝及驗證
raw data：

```powershell
python -m pip install --require-hashes -r requirements-lock.txt
python scripts/verify_secom_data.py
```

Primary temporal smoke run：

```powershell
python run_temporal_experiment.py --smoke-test
```

Primary temporal formal run：

```powershell
python run_temporal_experiment.py
```

若預設目錄已有完整輸出，請指定新的 research_v3 子目錄：

```powershell
python run_temporal_experiment.py --smoke-test --results-dir results/research_v3/temporal_smoke_02
```

Secondary random nested-CV benchmark：

```powershell
python run_experiment.py --smoke-test --results-dir results/research_v3/random_smoke_02
```

## Temporal 輸出契約

- `window_summary.csv`
- `feature_drift.csv`
- `validation_selection.csv`
- `temporal_test_predictions.csv`
- `temporal_test_metrics.csv`
- `capacity_utility_curve.csv`
- `capacity_utility_curve.png`
- `cost_threshold_sensitivity.csv`
- `sensitivity_analysis.csv`
- `aggregate_metrics.csv`
- `statistical_inference.csv`
- `resolved_config.yaml`
- `run_metadata.csv`
- `run_provenance.json`
- `output_manifest.json`

`run_provenance.json` 包含 git SHA/dirty state、resolved config hash、實際
raw-data hashes/variant、Python 與完整 package versions、OS/CPU 及 runtime。
`output_manifest.json` 對 manifest 以外的每個輸出記錄 size 與 SHA-256。

完成後驗證 schema 與 checksums：

```powershell
python scripts/validate_research_outputs.py --results-dir <results-dir> --protocol temporal_primary
```

Smoke run 只驗證 pipeline 與 artifact contract，不應把 smoke 數字更新到正式 manuscript。
