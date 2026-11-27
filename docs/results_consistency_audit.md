# Research v3 Manuscript Results Consistency Audit

> **歷史文件（2026-07-14 的核對，對象是當時的稿件）。** 稿件之後經過多次修訂（例如新增 5.6 節的探索性分析），這份核對不涵蓋目前的稿件；目前的數字核對以 `scripts/audit_report_numbers.py` 為準，它把稿件、中文報告與口頭報告指南裡的數字對回結果 CSV。「最終 audit 判定」一節提到的 dirty worktree 限制，已由乾淨 commit 重跑補強（`docs/clean_rerun_comparison_zh.md`）。

本文件記錄 `docs/manuscript_draft.md` 與兩套 research v3 正式輸出的核對結果。主稿的 primary evidence 只能來自 temporal formal CSV；nested-CV formal CSV 只能作為 secondary evidence。research_v2、legacy `reports/` 與 Streamlit/PyCaret artifacts 不納入主稿數字。

## 驗證來源

### Temporal primary

- 目錄：`results/research_v3/temporal_formal/`
- protocol：`temporal_primary`
- manifest-covered files：14
- config SHA-256：`2b289979493f1938c683ed4bec9f37e09991c8919330defa249b7c34a230dff1`
- 主要表：`temporal_test_metrics.csv`、`temporal_test_predictions.csv`、`aggregate_metrics.csv`、`statistical_inference.csv`、`window_summary.csv`、`feature_drift.csv`、`capacity_utility_curve.csv`

### Random nested-CV secondary

- 目錄：`results/research_v3/formal/`
- protocol：`random_stratified_nested_cv_secondary`
- manifest-covered files：10
- config SHA-256：`1a375635c060bb35827429dae6f4d06478148524e2953290dbeacd2b87a3e778`
- 主要表：`outer_fold_selections.csv`、`outer_test_metrics.csv`、`outer_test_predictions.csv`、`aggregate_metrics.csv`、`statistical_inference.csv`

兩個目錄均由 `scripts/validate_research_outputs.py` 驗證通過。任何 manuscript asset 都寫入 `docs/`，未修改正式目錄。

## Temporal 主稿數值核對

| 主稿敘述 | 正式欄位或計算 | 核對值 |
| --- | --- | ---: |
| 四個 temporal test windows | `temporal_test_metrics.csv` rows | 4 |
| Test rows | `sum(test_rows)` | 767 |
| Test fails | `sum(test_fails)` | 35 |
| Pooled fail prevalence | `35 / 767` | 0.045632 |
| Mean window recall | aggregate `recall.mean` | 0.125000 |
| Mean precision | aggregate `precision.mean` | 0.027778 |
| Mean AP | aggregate `average_precision.mean` | 0.106885 |
| Mean PR-AUC | aggregate `pr_auc.mean` | 0.153702 |
| Mean ROC-AUC | aggregate `roc_auc.mean` | 0.626555 |
| Mean cost/1,000 | aggregate `cost_per_1000_wafers.mean` | 4593.053892 |
| Mean review rate | aggregate `review_rate.mean` | 0.061946 |
| Mean top-20% recall | aggregate `recall_at_top_20_percent.mean` | 0.301587 |
| Mean top-20% lift | aggregate `lift_at_top_20_percent.mean` | 1.496907 |
| Mean Brier | aggregate `brier_score.mean` | 0.067049 |
| Mean prevalence Brier | aggregate `prevalence_baseline_brier_score.mean` | 0.044596 |
| Mean Brier skill | aggregate `brier_skill_score.mean` | -0.566957 |
| Mean log loss | aggregate `log_loss.mean` | 0.281948 |
| Mean prevalence log loss | aggregate `prevalence_baseline_log_loss.mean` | 0.196039 |

Pooled action counts directly sum the four non-overlapping rows in `temporal_test_metrics.csv`：

- TP = 2
- FP = 44
- FN = 33
- reviewed rows = 46
- pooled recall = 2 / 35 = 0.057143
- pooled precision = 2 / 46 = 0.043478
- pooled review rate = 46 / 767 = 0.059974
- pooled false alarms per detected fail = 44 / 2 = 22
- pooled number needed to inspect = 46 / 2 = 23

`aggregate_metrics.csv` 的 `false_alarms_per_detected_fail.mean=8.0` 與 `number_needed_to_inspect.mean=9.0` 只有 `n=1`，因為前三窗 TP=0、比值為 undefined。主稿因此同時揭露 pooled ratios，沒有把 8.0 當成四窗整體負擔。

## Temporal inference 核對

| Metric | Effect | 95% CI | Raw p | Adjusted p | 主稿解讀 |
| --- | ---: | ---: | ---: | ---: | --- |
| cost_per_1000_wafers | +146.023468 | [-118.644068, 474.576271] | 0.341329 | 0.341329 | 無成本改善證據，方向較差。 |
| brier_score | +0.023388 | [0.004148, 0.038845] | 0.012994 | 0.025987 | Exploratory secondary 顯示較差。 |
| log_loss | +0.088170 | [-0.002277, 0.152167] | 0.029485 | 0.029485 | CI 與 p-value 臨界判斷不一致，不做二元顯著性宣稱。 |

Effect 定義均為 selected procedure minus prevalence-only/no-review baseline；正值對三個 minimize endpoints 都是不利方向。

## Nested-CV secondary 核對

| Metric | Selected procedure | Baseline | Difference |
| --- | ---: | ---: | ---: |
| cost_per_sample | 3.526200 | 3.972416 | -0.446216 |
| recall | 0.837143 | 0.884286 | -0.047143 |
| precision | 0.103635 | 0.083736 | +0.019899 |
| average_precision | 0.194430 | 0.136101 | +0.058329 |
| pr_auc | 0.198162 | 0.142175 | +0.055987 |
| roc_auc | 0.729622 | 0.656509 | +0.073113 |
| brier_score | 0.068586 | 0.071425 | -0.002838 |
| brier_skill_score | -0.106489 | -0.153143 | +0.046654 |
| log_loss | 0.253670 | 0.280883 | -0.027213 |
| recall_at_top_20_percent | 0.470000 | 0.394762 | +0.075238 |

Primary cost inference 為 effect -0.446216、95% CI [-1.252348, 0.359916]、`p=0.199144`。四個 secondary endpoints 的 Holm-adjusted p-value 均為 1.0。主稿只將 cost、AP 與 ranking 的方向描述為 favorable，沒有宣稱 superiority。

`outer_fold_selections.csv` 顯示五個 outer folds 選出五個不同 candidate ID：random forest 3 次、XGBoost 2 次。主稿因此使用 selected procedure，而不是把其中一個 test-selected candidate 稱為 confirmatory best model。

## 圖表核對

`scripts/generate_research_v3_manuscript_assets.py` 先驗證兩個 formal manifests，再產生：

- `docs/figures/research_v3_temporal_pr_curves.png`
- `docs/figures/research_v3_nested_gain_lift.png`
- `docs/figures/research_v3_temporal_capacity_utility.png`
- `docs/figures/research_v3_temporal_calibration.png`
- `docs/figures/research_v3_temporal_drift.png`

Nested gain/lift 先在每個 outer fold 內計算，再跨 folds 取平均，避免直接把不同 fold candidate 的 score scale 當成同一量尺。Temporal PR 逐窗繪製；calibration 圖明確標為 workflow-level pooled diagnostic。

## 最終 audit 判定

- 主稿中沒有使用 research_v2 performance numbers。
- Abstract 與 Conclusion 由 temporal primary 驅動。
- Nested-CV 只作 secondary evidence。
- Primary/secondary/descriptive claim hierarchy 與正式 CSV 一致。
- Mean 與 pooled operational ratios 已清楚區分。
- 所有圖檔存在且位於 formal 目錄之外。
- 剩餘 reproducibility 限制為兩次正式執行均記錄 `git_dirty=true`；主稿已揭露。
