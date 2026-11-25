# Research v2 Results Summary

This summary is derived from the CSV files in `results/research_v2/`. It should be treated as the formal result source for the manuscript. Legacy `reports/` files and Streamlit demo outputs are not merged into this summary.

## Dataset

| Item | Value | Source |
| --- | ---: | --- |
| Data source | `raw_secom` | `dataset_summary.csv` |
| Samples | 1567 | `dataset_summary.csv` |
| Raw features | 590 | `dataset_summary.csv` |
| Missing values | 41951 | `dataset_summary.csv` |
| Pass count | 1463 | `dataset_summary.csv` |
| Fail count | 104 | `dataset_summary.csv` |
| Fail rate | 0.0664 | `dataset_summary.csv` |

Each configured seed uses a stratified 939/314/314 train/validation/test split. Each test split contains 21 failed samples.

## Run Status

The full run contains 320 successful experiments:

- 10 seeds
- 8 model families
- 4 imbalance strategies

Source: `experiment_status.csv`.

## Default Cost Setting

The default research cost matrix is:

```text
Cost = 100 * FN + 5 * FP
```

The best mean test-cost configuration is:

| Item | Value | Source |
| --- | --- | --- |
| Model | `random_forest` | `best_model_summary.csv` |
| Imbalance strategy | `class_weight` | `best_model_summary.csv` |
| Mean selected threshold | 0.075 | `best_model_summary.csv` |
| Seeds | 10 | `metric_ci_summary.csv` |

Thresholds are selected on validation data only and then evaluated on test data.

## Main Metrics

For `random_forest + class_weight`:

| Metric | Mean | 95% bootstrap CI | Source |
| --- | ---: | ---: | --- |
| Recall | 0.790 | 0.686-0.886 | `metric_ci_summary.csv` |
| Precision | 0.109 | 0.096-0.125 | `metric_ci_summary.csv` |
| PR-AUC | 0.177 | 0.154-0.204 | `metric_ci_summary.csv` |
| ROC-AUC | 0.725 | 0.695-0.751 | `metric_ci_summary.csv` |
| Cost score | 1156.0 | 1026.5-1295.5 | `metric_ci_summary.csv` |
| False-negative rate | 0.210 | 0.114-0.314 | `metric_ci_summary.csv` |
| Brier score | 0.062 | 0.061-0.063 | `metric_ci_summary.csv` |

## Fail Ranking

For `random_forest + class_weight`:

| Reviewed set | Mean recall | 95% bootstrap CI | Source |
| --- | ---: | ---: | --- |
| Top 5% highest risk | 0.129 | 0.100-0.157 | `metric_ci_summary.csv` |
| Top 10% highest risk | 0.248 | 0.205-0.286 | `metric_ci_summary.csv` |
| Top 20% highest risk | 0.448 | 0.405-0.495 | `metric_ci_summary.csv` |

The strongest mean top-20% ranking configuration is `random_forest + adasyn` at 0.476. This is separate from the lowest-cost threshold configuration.

## Paired Comparisons

Against `random_forest + no_resampling`, `random_forest + class_weight` has lower mean cost and higher mean recall, but these differences are not statistically significant at `p < 0.05` with 10 paired seeds. ROC-AUC is significant in this comparison.

Against `logistic_regression + no_resampling`, the selected configuration improves cost, recall, ROC-AUC, and PR-AUC with paired Wilcoxon p-values below 0.05.

Source: `paired_comparisons.csv`.

## Ablation

The fixed 0.5 threshold variant nearly eliminates fail detection:

- mean recall: 0.010
- mean false-negative rate: 0.990
- mean cost score: 2081.5

The validation-F2 threshold variant has slightly lower mean test cost than the default cost-threshold variant in this repeated-split summary. This should be interpreted cautiously and should not be used to claim that the default cost threshold is globally optimal under all validation-selection rules.

Source: `ablation_results.csv`.

## Cost Sensitivity

The preferred model and threshold change with the assumed false-negative:false-positive cost ratio:

| Cost ratio | Best model | Strategy | Mean threshold | Mean recall | Mean cost |
| --- | --- | --- | ---: | ---: | ---: |
| 100:5 | random_forest | class_weight | 0.075 | 0.790 | 1156.0 |
| 50:5 | xgboost | no_resampling | 0.075 | 0.381 | 836.0 |
| 20:5 | logistic_regression | class_weight | 0.915 | 0.148 | 407.0 |
| 10:5 | random_forest | class_weight | 0.445 | 0.029 | 210.5 |
| 5:5 | balanced_random_forest | class_weight | 0.815 | 0.010 | 104.0 |

Source: `cost_sensitivity.csv`.

## Calibration

For `random_forest + class_weight`:

| Probability source | Mean Brier score | Source |
| --- | ---: | --- |
| Uncalibrated | 0.0618 | `calibration_summary.csv` |
| Sigmoid validation-calibrated | 0.0607 | `calibration_summary.csv` |

Calibration is exploratory because high-risk bins contain few failed samples.

## SHAP Status

Formal SHAP artifacts are not present in `results/research_v2/`. Existing SHAP files outside this directory are legacy or exploratory artifacts and should not be reported as formal research_v2 results.

## Interpretation Limits

- This is not production-ready.
- This is not fab-ready.
- This is not external validation.
- This is not causal root-cause diagnosis.
- The dataset contains only 104 failed samples.
- Precision is low under the high-recall default cost policy, so overkill must be discussed clearly.
