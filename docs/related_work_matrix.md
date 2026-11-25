# Related Work Matrix

This matrix supports the manuscript framing:

```text
Leakage-safe, cost-sensitive fail ranking on SECOM with temporal primary validation and random nested-CV secondary analysis
```

Only author manuscripts, dataset-owner pages, publisher/DOI records, or an institutional technical-report page are treated as verified sources. “Not central” means the cited work has a different research objective; it is not a claim that the work is deficient.

## Verified methodological sources

| Area | Primary source | Verified detail used in this project | Boundary for this project |
| --- | --- | --- | --- |
| SECOM dataset | McCann and Johnston, [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), DOI [10.24432/C54305](https://doi.org/10.24432/C54305) | 1,567 instances, 104 fails, missing values, separate labels/timestamps, public semiconductor context. | UCI's feature-selection motivation is not evidence of causal discovery in this study. |
| Semiconductor data engineering | Turney, [Data Engineering for the Analysis of Semiconductor Manufacturing Data](https://arxiv.org/abs/cs/0212040) | Representation and target construction are scientific design choices in semiconductor analysis. | Used to motivate documented preprocessing, not process-rule discovery. |
| SMOTE | Chawla et al., [JAIR 2002](https://www.jair.org/index.php/jair/article/view/10302) | Synthetic minority oversampling for imbalanced learning. | Applied, when searched, only within training partitions. |
| ADASYN | He et al., [IJCNN 2008](https://doi.org/10.1109/IJCNN.2008.4633969) | Adaptive synthetic sampling with greater emphasis on difficult minority examples. | Supported by the shared implementation but not searched in either formal v3 protocol. |
| Balanced random forest | Chen, Liaw, and Breiman, [UC Berkeley Technical Report 666](https://statistics.berkeley.edu/tech-reports/666) | Random-forest approaches combining imbalance-aware sampling or cost sensitivity. | Shared implementation permits only its internal balancing, but it was not in the formal v3 search. |
| EasyEnsemble | Liu, Wu, and Zhou, [IEEE TSMC-B 2009](https://doi.org/10.1109/TSMCB.2008.2007853) | Multiple majority-class subsets combined as an ensemble. | Shared implementation rejects redundant external resampling; not in formal v3 search. |
| Cost-sensitive learning | Zadrozny, Langford, and Abe, [ICDM 2003](https://doi.org/10.1109/ICDM.2003.1250950) | Established learning framework for unequal error costs. | This project exposes a threshold-level scenario cost and does not claim learned or fab-approved economics. |
| Calibration | Zadrozny and Elkan, [KDD 2002](https://doi.org/10.1145/775047.775151); Niculescu-Mizil and Caruana, [ICML 2005](https://doi.org/10.1145/1102351.1102430) | Score-to-probability calibration; empirical comparison of sigmoid and isotonic correction. | Calibration is training-only and is evaluated against a training-prevalence comparator. |
| Precision-recall evaluation | Saito and Rehmsmeier, [PLOS ONE 2015](https://doi.org/10.1371/journal.pone.0118432) | PR evaluation is more informative than ROC alone under class imbalance. | The manuscript distinguishes AP from trapezoidal PR-AUC and adds gain/lift. |
| Leakage | Kapoor and Narayanan, [Patterns 2023](https://doi.org/10.1016/j.patter.2023.100804) (preprint arXiv:2207.07048) | Leakage can make ML-based scientific claims overoptimistic. | Split-specific preprocessing, resampling, calibration, selection, and threshold fitting are explicit. |
| Correlated CV inference | Nadeau and Bengio, [Machine Learning 2003](https://doi.org/10.1023/A:1024068626366) | Cross-validation comparisons need dependence-aware variance treatment. | Used only for the five paired outer-fold secondary comparison. |
| Dependent bootstrap | Künsch, [Annals of Statistics 1989](https://doi.org/10.1214/aos/1176347265) | Moving blocks preserve local dependence when resampling ordered observations. | Used for temporal row-level paired inference with a pre-specified block length. |
| Multiple testing | Holm, *Scandinavian Journal of Statistics* 6, 65-70 (1979) | Sequentially rejective family-wise error control. | Applied to the pre-declared secondary endpoints within each protocol. |

## Closest semiconductor and SECOM studies

| Source | Dataset/setting | Main emphasis | Evaluation distinction | How the current study differs |
| --- | --- | --- | --- | --- |
| UCI SECOM baseline | Public SECOM | Feature selection and balanced error rate | Cross-validation benchmark | Current work starts from verified raw files and adds chronological primary validation, operational cost, calibration baselines, and inference. |
| Turney | Semiconductor manufacturing data | Data engineering and representation | Knowledge/data construction rather than a like-for-like SECOM leaderboard | Current work operationalizes leakage boundaries on anonymous public data. |
| Zhou et al., [Quantile Online Learning for Semiconductor Failure Analysis](https://doi.org/10.1109/ICASSP49357.2023.10097116) | SECOM plus device-level defect datasets | Online quantile learning | Online/algorithmic failure analysis | Current work does not propose online learning; it evaluates a pre-specified batch selection workflow under expanding temporal windows. |
| Farrag, Ghali, and Jin, [Rare Class Prediction Model](https://arxiv.org/abs/2406.04533) | Public SECOM | Feature voting, imputation, resampling, and rare-class prediction | Random five-fold evaluation in the author manuscript | Current work makes temporal cost, calibration, review capacity, and the held-out selection boundary central. |
| Zhai et al., [Explainable AutoML](https://arxiv.org/abs/2403.12381) | Semiconductor yield/defect setting | Adaptive AutoML and explanation | Domain-specific automated optimisation | Current work is a compact public-data benchmark and makes no causal or deployment claim from anonymous features. |

## Conservative gap statement

> Prior semiconductor and SECOM studies address feature engineering, rare-class learning, online adaptation, model automation, or explanation. This study contributes a reproducible public-SECOM benchmark in which chronological future-window testing is primary, random nested-CV is secondary, all selection boundaries are explicit, and cost, review capacity, ranking, calibration baselines, confidence intervals, and multiplicity are reported together.

This statement does not claim that prior work ignored leakage or that the current workflow is state of the art.

## Claims excluded from the manuscript

- No new algorithm.
- No “best model” selected from outer-test results.
- No state-of-the-art claim across incomparable splits or datasets.
- No production readiness or autonomous wafer-release recommendation.
- No external fab, product, tool, chamber, or recipe validation.
- No causal root-cause claim from anonymous features, PSI, or feature attribution.
- No use of legacy PyCaret/Streamlit artifacts or research_v2 numbers as formal v3 evidence.
