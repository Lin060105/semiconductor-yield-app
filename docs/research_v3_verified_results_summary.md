# Research v3 Verified Results Summary

This file is generated from manifest-validated formal CSV outputs. It is a manuscript aid, not a new formal result directory.

## Provenance gates

| Protocol | Manifest files | Resolved-config SHA-256 | Git SHA | Dirty at run time |
| --- | ---: | --- | --- | --- |
| Temporal primary | 14 | `2b289979493f1938c683ed4bec9f37e09991c8919330defa249b7c34a230dff1` | `0f5af2c1c66c7349a14a1b2742806b2b7d43d647` | True |
| Random nested-CV secondary | 10 | `1a375635c060bb35827429dae6f4d06478148524e2953290dbeacd2b87a3e778` | `0f5af2c1c66c7349a14a1b2742806b2b7d43d647` | True |

## Temporal primary results

| Window | Test rows | Fails | Fail rate | Selected model | Strategy | Calibration | Threshold | Recall | Precision | AP | Cost/1,000 | Review rate |
| ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 200 | 7 | 0.0350 | logistic_regression | class_weight | none | 0.958450 | 0.0000 | 0.0000 | 0.0940 | 3675.00 | 0.0250 |
| 1 | 200 | 6 | 0.0300 | random_forest | class_weight | sigmoid | 0.107692 | 0.0000 | 0.0000 | 0.0673 | 3175.00 | 0.0250 |
| 2 | 200 | 18 | 0.0900 | random_forest | no_resampling | none | 0.116530 | 0.0000 | 0.0000 | 0.0922 | 9630.00 | 0.0900 |
| 3 | 167 | 4 | 0.0240 | logistic_regression | no_resampling | none | 0.085545 | 0.5000 | 0.1111 | 0.1741 | 1892.22 | 0.1078 |

### Pooled non-overlapping temporal action counts

- TP=2, FP=44, FN=33, reviewed=46, rows=767.
- Pooled recall=0.057143; precision=0.043478; review rate=0.059974.
- Pooled false alarms per detected fail=22.000000; number needed to inspect=23.000000.
- The across-window means for the last two ratios use only windows with at least one detected fail; the pooled ratios retain the zero-detection windows.

### Mean across four temporal windows

| Metric | Mean |
| --- | ---: |
| recall | 0.125000 |
| precision | 0.027778 |
| average_precision | 0.106885 |
| pr_auc | 0.153702 |
| roc_auc | 0.626555 |
| cost_per_1000_wafers | 4593.053892 |
| utility_per_1000_wafers | -119.251497 |
| review_rate | 0.061946 |
| false_alarms_per_detected_fail | 8.000000 |
| number_needed_to_inspect | 9.000000 |
| recall_at_top_20_percent | 0.301587 |
| lift_at_top_20_percent | 1.496907 |
| brier_score | 0.067049 |
| prevalence_baseline_brier_score | 0.044596 |
| brier_skill_score | -0.566957 |
| log_loss | 0.281948 |
| prevalence_baseline_log_loss | 0.196039 |

### Temporal inference

Effects are selected procedure minus the stated baseline. Secondary p-values are Holm-adjusted.

| Metric | Role | Effect | 95% CI | Raw p | Adjusted p | Favors selected |
| --- | --- | ---: | --- | ---: | ---: | --- |
| cost_per_1000_wafers | primary | 146.023468 | [-118.644068, 474.576271] | 0.341329 | 0.341329 | False |
| brier_score | secondary | 0.023388 | [0.004148, 0.038845] | 0.012994 | 0.025987 | False |
| log_loss | secondary | 0.088170 | [-0.002277, 0.152167] | 0.029485 | 0.029485 | False |

## Random nested-CV secondary results

| Metric | Selected procedure | Pre-specified baseline | Difference |
| --- | ---: | ---: | ---: |
| recall | 0.837143 | 0.884286 | -0.047143 |
| precision | 0.103635 | 0.083736 | +0.019899 |
| average_precision | 0.194430 | 0.136101 | +0.058329 |
| pr_auc | 0.198162 | 0.142175 | +0.055987 |
| roc_auc | 0.729622 | 0.656509 | +0.073113 |
| cost_per_sample | 3.526200 | 3.972416 | -0.446216 |
| brier_score | 0.068586 | 0.071425 | -0.002838 |
| brier_skill_score | -0.106489 | -0.153143 | +0.046654 |
| log_loss | 0.253670 | 0.280883 | -0.027213 |
| recall_at_top_20_percent | 0.470000 | 0.394762 | +0.075238 |

### Outer-fold selections

| Fold | Model | Strategy | Features | Calibration | Threshold | Hyperparameters |
| ---: | --- | --- | --- | --- | ---: | --- |
| 0 | random_forest | no_resampling | all | sigmoid | 0.064945 | `{"max_depth":10,"min_samples_leaf":2,"n_estimators":120}` |
| 1 | xgboost | class_weight | 80 | none | 0.071497 | `{"learning_rate":0.05,"max_depth":3,"n_estimators":120}` |
| 2 | xgboost | no_resampling | 80 | none | 0.023545 | `{"learning_rate":0.05,"max_depth":3,"n_estimators":120}` |
| 3 | random_forest | class_weight | all | none | 0.085314 | `{"max_depth":10,"min_samples_leaf":2,"n_estimators":120}` |
| 4 | random_forest | class_weight | 80 | sigmoid | 0.068947 | `{"max_depth":6,"min_samples_leaf":2,"n_estimators":120}` |

### Nested-CV inference

| Metric | Role | Effect | 95% CI | Raw p | Adjusted p | Favors selected |
| --- | --- | ---: | --- | ---: | ---: | --- |
| cost_per_sample | primary | -0.446216 | [-1.252348, 0.359916] | 0.199144 | 0.199144 | True |
| average_precision | secondary | 0.058329 | [-0.068689, 0.185347] | 0.271334 | 1.000000 | True |
| recall | secondary | -0.047143 | [-0.348566, 0.254280] | 0.686512 | 1.000000 | False |
| brier_skill_score | secondary | 0.046654 | [-0.468103, 0.561411] | 0.813720 | 1.000000 | True |
| log_loss | secondary | -0.027213 | [-0.096844, 0.042419] | 0.338916 | 1.000000 | True |

## Interpretation guardrails

- The temporal protocol is primary and its confirmatory cost comparison is not statistically supported.
- Mean temporal recall is 0.125; three of four windows detect no failed sample at the selected threshold.
- Temporal Brier score is worse than the prevalence baseline on average; probability scores must not be presented as deployment-ready risk estimates.
- Nested-CV directions for cost, AP, and top-20% recall are favorable, but the corrected primary interval crosses zero and all Holm-adjusted secondary p-values equal 1.0.
- Five different candidates are selected in five outer folds, so configuration selection is unstable.
- Temporal test fail rates range from 0.0240 to 0.0900.
- The cost values are scenario-based research units, not fab-approved currency or economics.

## Generated figures

- `docs/figures/research_v3_temporal_pr_curves.png`
- `docs/figures/research_v3_nested_gain_lift.png`
- `docs/figures/research_v3_temporal_capacity_utility.png`
- `docs/figures/research_v3_temporal_calibration.png`
- `docs/figures/research_v3_temporal_drift.png`
