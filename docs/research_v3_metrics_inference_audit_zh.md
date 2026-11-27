# Research v3 指標與統計推論稽核

> **歷史文件（寫於 2026-11 的乾淨重跑之前）。** 「稽核限制」一節提到的 clean-tag rerun 之後已完成，稿件用到的數字全部重現（`docs/clean_rerun_comparison_zh.md`）。最新狀態見 `docs/project_report_zh.md` 第 8 節。

稽核日期：2026-07-14

## 稽核結論

Research v3 的正式輸出已具備清楚的 endpoint hierarchy、paired effect definition、dependence-aware inference、multiplicity correction、AP/PR-AUC 區分、calibration baseline 與 threshold provenance。兩個正式目錄均通過 output schema、provenance 與 SHA-256 manifest 驗證。

## Endpoint hierarchy

| Protocol | Primary endpoint | Comparator | Secondary endpoints | Inference |
| --- | --- | --- | --- | --- |
| Temporal primary | `cost_per_1000_wafers` | training-prevalence/no-review baseline | Brier score、log loss | 767 unique ordered test rows；paired moving-block bootstrap；2,000 iterations；block length 25 |
| Random nested-CV secondary | `cost_per_sample` | pre-specified logistic baseline | AP、recall、Brier skill、log loss | 5 paired outer folds；corrected resampled inference；dependence correction 0.45 |

每個 protocol 只有一個 confirmatory primary endpoint。Secondary family 內使用 Holm correction；precision、PR-AUC、ROC-AUC、top-k 與 calibration intercept/slope 等維持 descriptive/exploratory 層級。

## Effect definition

所有 effect 都定義為：

```text
selected procedure - comparator
```

- 對 cost、Brier、log loss 等 minimize metrics：負值有利 selected procedure。
- 對 AP、recall、Brier skill 等 maximize metrics：正值有利 selected procedure。
- CSV 另有 `effect_favors_selected`，但稿件仍需同時看 effect、CI 與 direction，不能只看布林欄位。

## Temporal formal inference

| Metric | Effect | 95% CI | Raw p | Adjusted p | 判讀 |
| --- | ---: | ---: | ---: | ---: | --- |
| cost_per_1000_wafers | +146.023468 | [-118.644068, 474.576271] | 0.341329 | 0.341329 | Primary 未支持成本改善。 |
| brier_score | +0.023388 | [0.004148, 0.038845] | 0.012994 | 0.025987 | Secondary 顯示 selected 較差。 |
| log_loss | +0.088170 | [-0.002277, 0.152167] | 0.029485 | 0.029485 | 方向較差；CI 與 p-value 的 0.05 判斷不一致，不做二元顯著性宣稱。 |

Temporal test windows 不重疊；`duplicate_test_evaluations_collapsed=0`。Inference unit 是 unique temporally ordered source row，而不是把四窗 aggregate means 當四個 iid observations。

## Nested-CV formal inference

| Metric | Effect | 95% CI | Raw p | Adjusted p | 判讀 |
| --- | ---: | ---: | ---: | ---: | --- |
| cost_per_sample | -0.446216 | [-1.252348, 0.359916] | 0.199144 | 0.199144 | Primary 方向有利但未支持。 |
| average_precision | +0.058329 | [-0.068689, 0.185347] | 0.271334 | 1.000000 | Secondary 未支持。 |
| recall | -0.047143 | [-0.348566, 0.254280] | 0.686512 | 1.000000 | Secondary 未支持且方向較差。 |
| brier_skill_score | +0.046654 | [-0.468103, 0.561411] | 0.813720 | 1.000000 | Secondary 未支持。 |
| log_loss | -0.027213 | [-0.096844, 0.042419] | 0.338916 | 1.000000 | Secondary 未支持。 |

五個 outer folds 使用重疊 training sets，因此不把 fold values 當 iid。`aggregate_metrics.csv` 是 descriptive correlated-fold summary；正式推論只讀 `statistical_inference.csv`。

## AP 與 PR-AUC

- `average_precision` 使用 `sklearn.metrics.average_precision_score`。
- `pr_auc` 是 precision-recall curve 的 trapezoidal area。
- 兩者不是同義詞，稿件與表格必須分欄。
- Uninformative ranking 的 AP 參考值為 prevalence；temporal pooled prevalence 為 35/767 = 0.045632，但逐窗 AP 應優先與該窗 prevalence 對照。

## Calibration

- Sigmoid calibrator 只使用 training-only inner OOF raw scores。
- Threshold selection 使用 calibrator 轉換後的 validation/inner-OOF scores。
- Brier 與 log-loss comparator 是 training-prevalence-only constant probability。
- Temporal mean Brier skill 為 -0.566957，nested-CV selected 與 baseline 的 mean Brier skill 也都小於 0；不得將 score 宣稱為可靠部署機率。
- Calibration intercept/slope 在 fail 數少、score variation 小時可能不穩，維持 descriptive。

## Threshold audit

Research v3 使用所有 unique validation score breakpoints，加上一個 no-positive sentinel。每次 selection 都記錄：

- search method
- candidate count
- lower/upper boundary hit
- tie count
- deterministic tie-breaking rule
- calibration source 與 OOF row/fold counts

Temporal threshold 另受 20% validation review cap 約束；nested threshold 依 `100*FN + 5*FP` 選擇。Future test labels 不參與 threshold selection。

## 稽核限制

- Temporal 只有 35 個 future-test fails；四窗 threshold metrics 高度離散。
- Nested-CV 只有五個 paired folds；CI 寬且 power 低。
- Moving-block bootstrap 的 block length=25 是預先設定但仍是分析假設，未涵蓋所有可能 dependence structure。
- Non-significant 不代表 equivalence；adjusted `p=1.0` 也不表示 effect 恰為零。
- 正式 runs 記錄 `git_dirty=true`；雖然 hashes 與 manifests 完整，clean-tag rerun 仍是 archival improvement。

## 品質門檻

2026-07-14 在 CPython 3.9.25 專案環境驗證：

- `pip check`：通過。
- raw SECOM hashes：通過。
- `pytest tests/ -q`：53 passed。
- `flake8 experiments --count --statistics`：0。
- Temporal formal validator：通過。
- Nested-CV formal validator：通過。
