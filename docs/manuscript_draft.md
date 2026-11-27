# Leakage-Safe, Cost-Sensitive Fail Ranking on SECOM: A Temporal Stress Test with Nested-CV Secondary Analysis

## Abstract

Semiconductor fail ranking is an imbalanced decision problem in which an escaped fail and an unnecessary review need not have equal consequences. We evaluate a leakage-safe, cost-sensitive workflow on the public SECOM dataset (1,567 samples, 104 fails, and 590 anonymous sensor features). The primary protocol is a four-window, expanding-window temporal evaluation. Within each window, preprocessing, model fitting, optional calibration, candidate selection, and threshold selection use only training or immediately preceding validation data; the future test window is used once. A five-fold random nested cross-validation (nested-CV) protocol is retained as secondary evidence.

Temporal performance was weak. Across the four test windows, mean average precision (AP) was 0.107 against a pooled fail prevalence of 0.046, mean window recall was 0.125, mean precision was 0.028, mean review rate was 0.062, and the window-mean operational cost was 4,593.1 scenario units per 1,000 wafers. Only 2 of 35 temporal test fails were detected in total. Pooled over the 767 test rows, the selected procedure cost 4,709.3 units per 1,000 wafers against 4,563.2 for a no-review baseline, a primary effect of +146.0 (95% block-bootstrap confidence interval [CI] -118.6 to 474.6; raw *p*=0.341), so the temporal protocol did not support cost improvement. Mean Brier score was 0.0670 versus 0.0446 for the prevalence baseline, with a Brier-score difference of +0.0234 (95% CI 0.0041 to 0.0388; Holm-adjusted *p*=0.026). This deficit was concentrated in the first window, where the cost-based selection rule chose an uncalibrated class-weighted model, so the scores produced by this procedure should not be read as probabilities; the result cannot be attributed to temporal shift alone.

In secondary nested-CV, the selected procedure had lower mean cost per sample than a pre-specified logistic-regression baseline (3.526 versus 3.972), but the corrected effect was inconclusive (-0.446; 95% CI -1.252 to 0.360; *p*=0.199). AP and top-20% recall were descriptively higher, but no multiplicity-adjusted secondary comparison was supported, a different candidate was selected in every outer fold, and the selected thresholds flagged on average 54% of wafers. The two protocols also differ in cost function, review cap, comparator, and search space, so the contrast between them is descriptive rather than an estimate of the effect of chronological ordering. The main contribution is therefore a reproducible benchmark and an explicit negative temporal stress test, not a new algorithm, a state-of-the-art claim, a production-ready policy, or causal root-cause diagnosis.

## 1. Introduction

Accuracy is a poor stand-alone objective for SECOM because only 104 of 1,567 samples are labelled as fails. A model can be accurate while missing the minority class, and an apparently strong random-split result can be operationally misleading if preprocessing, calibration, threshold selection, or model selection use information from the evaluation data. Semiconductor review decisions also have asymmetric consequences: a false negative can represent an escaped fail, while a false positive consumes inspection capacity and can represent overkill.

This study asks a narrower and more auditable question: can a pre-specified, leakage-safe selection workflow rank and flag future SECOM failures at useful cost under chronological distribution shift? Three design choices follow from that question:

1. Temporal evaluation is primary; random nested-CV is secondary.
2. Candidate and threshold selection occur before the relevant test labels are accessed.
3. Discrimination, ranking, calibration, review capacity, and scenario-based cost are reported together.

The contribution is an evaluation workflow rather than a learning algorithm. It makes negative evidence visible: temporal performance degrades sharply, calibration is worse than a prevalence-only comparator, and random nested-CV advantages are uncertain with five outer folds. This framing is intentionally limited to reproducible internal benchmarking on one public dataset.

## 2. Related Work

### 2.1 Semiconductor and SECOM studies

The [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom) contains high-dimensional, incomplete sensor measurements, pass/fail labels, and timestamps. Turney's [semiconductor data-engineering study](https://arxiv.org/abs/cs/0212040) emphasizes that representation and target construction are part of the scientific problem, rather than neutral implementation details. More recent author manuscripts demonstrate that SECOM remains in use: Zhou et al. study [quantile online learning for semiconductor failure analysis](https://arxiv.org/abs/2303.07062), while Farrag et al. examine a [rare-class prediction workflow](https://arxiv.org/abs/2406.04533). Zhai et al. propose an [explainable AutoML workflow for semiconductor yield enhancement](https://arxiv.org/abs/2403.12381), illustrating a broader emphasis on automated selection and explanation.

These studies are not directly interchangeable. They differ in datasets, access to domain information, evaluation splits, online versus batch learning, and whether the goal is algorithmic novelty, feature discovery, or operational evaluation. Anonymous SECOM features cannot support physical process attribution, and a public single-dataset result cannot establish cross-fab validity.

### 2.2 Imbalance, cost, and calibration

[SMOTE](https://www.jair.org/index.php/jair/article/view/10302) and [ADASYN](https://doi.org/10.1109/IJCNN.2008.4633969) generate synthetic minority examples. [Balanced random forests](https://statistics.berkeley.edu/tech-reports/666) and [EasyEnsemble](https://doi.org/10.1109/TSMCB.2008.2007853) integrate sampling with ensemble learning. These are established methods, not contributions of this work. Any resampling in the present workflow is fitted only inside training data.

Cost-sensitive learning makes asymmetric errors explicit; cost-proportionate weighting is one established formulation ([Zadrozny et al.](https://doi.org/10.1109/ICDM.2003.1250950)). Here, costs define a transparent threshold policy rather than a claim about actual fab economics. Probability calibration is also evaluated because scores used for decision support should be checked as probabilities, not only as rankings. Sigmoid and isotonic calibration are discussed empirically by [Niculescu-Mizil and Caruana](https://doi.org/10.1145/1102351.1102430), and score-to-probability calibration by [Zadrozny and Elkan](https://doi.org/10.1145/775047.775151).

Under severe imbalance, precision-recall analysis is more revealing than ROC analysis alone ([Saito and Rehmsmeier](https://doi.org/10.1371/journal.pone.0118432)). We therefore distinguish AP from trapezoidal PR-AUC and also report cumulative gain, lift, and recall within fixed review fractions.

### 2.3 Leakage and inferential restraint

Leakage can create overoptimistic scientific claims when preprocessing or model selection accesses held-out information ([Kapoor and Narayanan](https://doi.org/10.1016/j.patter.2023.100804)). The present implementation fits all feature filters, imputation, feature selection, scaling, resampling, calibration, candidate selection, and thresholds within the appropriate training or validation boundary.

Correlated cross-validation results are not treated as independent replicates. The secondary nested-CV comparison uses the corrected resampled approach motivated by [Nadeau and Bengio](https://doi.org/10.1023/A:1024068626366). The chronological primary analysis uses a paired block bootstrap with circular wrap-around, following the dependence-preserving rationale of block resampling introduced by [Künsch](https://doi.org/10.1214/aos/1176347265). Secondary endpoints use Holm's step-down multiplicity correction (Holm, 1979).

### 2.4 Closest-work comparison

| Study | Data and setting | Evaluation emphasis | Cost/calibration/ranking emphasis | Relation to this work |
| --- | --- | --- | --- | --- |
| UCI SECOM baseline | Public SECOM | Feature selection with cross-validation and balanced error rate | Not an operational cost study | Establishes the dataset and an original benchmark context. |
| Turney | Semiconductor manufacturing data | Data engineering and representation | Not the central reported focus | Motivates treating data construction as part of the method. |
| Zhou et al. (2023) | SECOM plus device-level defect datasets | Online quantile learning and failure analysis | Online adaptation is central; not a like-for-like cost benchmark | Provides recent semiconductor failure-analysis context. |
| Farrag et al. (2024 preprint) | Public SECOM | Rare-class feature voting, resampling, and random five-fold evaluation | Reports rare-class metrics; temporal cost and calibration are not the central design | Closest recent SECOM rare-class workflow, but with a different selection protocol. |
| Zhai et al. (2024 preprint) | Semiconductor yield/defect setting | Explainable AutoML and adaptive modelling | Automation and explanation are central | Broader AutoML context; not a like-for-like public-SECOM temporal benchmark. |
| This study | Public SECOM | Expanding-window primary validation plus random nested-CV secondary analysis | Explicit review cap, cost, AP, gain/lift, calibration baselines, and dependence-aware inference | Contributes a reproducible evaluation and temporal stress test, not a new classifier. |

## 3. Data and Study Design

### 3.1 Dataset and integrity

The raw inputs are `data/secom_features.txt` and `data/secom_labels.txt`. The pipeline reads 1,567 rows and 590 anonymous sensor columns, parses the separate timestamps, and maps pass/fail labels to 0/1. There are 1,463 passes, 104 fails (6.64%), and 41,951 missing feature values. The UCI dataset DOI is [10.24432/C54305](https://doi.org/10.24432/C54305). Before both formal runs, the two local files were checked against recorded official-file byte sizes and SHA-256 hashes.

### 3.2 Protocol flow

```mermaid
flowchart TD
    A["Raw SECOM: 1,567 rows, 590 anonymous features, label and timestamp"] --> B["Verify file hashes and parse timestamps"]
    B --> C["Primary: sort chronologically"]
    B --> D["Secondary: five stratified outer folds"]
    C --> E["Expanding training window"]
    E --> F["Immediately following validation window: candidate and threshold selection"]
    F --> G["Future test window: one evaluation"]
    G --> H["Four windows: 200, 200, 200, and 167 test rows"]
    D --> I["Three inner folds: candidate and threshold selection"]
    I --> J["Outer test fold: one evaluation"]
    J --> K["Aggregate five paired outer-fold results"]
```

The primary protocol begins with 600 training rows, followed by 200 validation and 200 test rows. The origin advances by 200 rows, training expands, and identical timestamps are kept in the same segment. The final partial test window contains 167 rows. Across the four non-overlapping temporal tests, 767 rows and 35 fails are evaluated from 12 September to 17 October 2008. Because the origin advances by one segment, the test segment of window *w* is reused as the validation segment of window *w*+1; those rows are in the past relative to the later test and their reuse does not expose future labels. The validation segments contain 6, 7, 6, and 18 fails, and the training fail rate falls from 10.5% in window 0 to 6.8% in window 3 while test fail rates range from 2.4% to 9.0%.

The secondary protocol uses five stratified outer folds and one repeat. Each outer-training partition contains a three-fold stratified inner selection loop. Every source row is evaluated once per role across the five outer tests.

## 4. Methods

### 4.1 Leakage-safe preprocessing

Within each training partition, the pipeline:

1. removes all-null and zero-variance columns;
2. fits median imputation;
3. optionally selects the 80 highest ANOVA F-score features, or retains all eligible features; and
4. fits standard scaling.

The fitted transformation is applied unchanged to validation and test data. SMOTE or class weighting, when configured, is applied only inside model-training data. A calibrated candidate obtains its sigmoid calibrator from three-fold out-of-fold predictions produced entirely within the relevant training partition; validation and test labels never fit the calibrator. The calibrator is a logistic regression fitted to the raw base-model score with scikit-learn's default L2 penalty (`C=1.0`). It is therefore a regularised variant of sigmoid calibration rather than unpenalised Platt scaling, and it compresses calibrated scores (Section 5.2).

### 4.2 Candidate search and compatibility

The formal v3 search is deliberately smaller than the repository-wide compatibility matrix. “Supported” below means the implementation permits the pairing; it does not mean the model was evaluated in either formal v3 protocol.

| Model | Shared allowed strategies | Temporal primary search | Nested-CV secondary search |
| --- | --- | --- | --- |
| Logistic regression | none, SMOTE, ADASYN, class weight | none, class weight | none, class weight |
| Random forest | none, SMOTE, ADASYN, class weight | none, class weight | none, SMOTE, class weight |
| XGBoost | none, SMOTE, ADASYN, class weight | not searched | none, class weight |
| LightGBM / CatBoost | none, SMOTE, ADASYN, class weight | not searched | not searched |
| Balanced random forest / EasyEnsemble | none only | not searched | not searched |
| Isolation forest | none only | not searched | not searched |

Internally balanced ensembles and the unsupervised detector reject external resampling or class-weight combinations that would be incompatible, redundant, or no-ops.

### 4.3 Hyperparameters

| Component | Temporal primary | Nested-CV secondary |
| --- | --- | --- |
| Feature count | 80 | 80 or all eligible features |
| Calibration | none or sigmoid | none or sigmoid |
| Logistic regression | `C=1.0`, `solver=liblinear` | `C` in {0.1, 1.0}, `solver=liblinear` |
| Random forest | 120 trees, depth 10, minimum leaf 2 | 120 trees, depth in {6, 10}, minimum leaf 2 |
| XGBoost | not searched | 120 trees, depth 3, learning rate in {0.05, 0.08} |
| Temporal validation candidates | 8 total | not applicable |
| Nested candidates | not applicable | 56 total |

The temporal primary protocol compares logistic regression and random forest because its role is a deployment-like stress test, not an open-ended model tournament. The broader secondary search evaluates whether random stratified nesting changes the descriptive picture.

### 4.4 Selection and thresholds

For temporal window (w), each candidate is fitted on the expanding training segment and scored on the next validation segment. Threshold candidates are every unique validation score plus a no-positive sentinel. The selected threshold minimizes validation operational cost subject to review rate ≤ 20%; ties minimize false negatives, then review rate, then threshold. The chosen candidate and threshold are frozen before evaluating the future test segment. Candidates are ranked by validation operational cost, then false negatives, then AP, then candidate ID; calibration quality is not a selection criterion. The frozen model is the one fitted on the training segment only: the 200 validation rows are not added back before scoring the test segment, so the scoring model is one segment older than the data it is applied to.

For nested-CV, each candidate produces inner out-of-fold scores. Candidate-specific thresholds use the same unique-score principle and minimize:

\[
\operatorname{Cost}_{nested}=100\,FN+5\,FP.
\]

Ties then minimize false-negative rate, maximize AP, minimize Brier score, and minimize threshold; the final deterministic tie-breaker is candidate ID. The candidate and threshold selected inside the outer-training data are evaluated once on the outer-test fold. The pre-specified comparator is logistic regression with 80 features, no resampling, no calibration, `C=1.0`, and `liblinear`.

### 4.5 Operational cost and review capacity

The primary temporal scenario defines:

\[
\operatorname{Cost}_{temporal}=100\,FN+2\,(TP+FP)+5\,FP,
\]

where 100 is the fail-escape cost, 2 is the cost for every reviewed wafer, and 5 is the additional overkill/false-alarm cost. Cost per 1,000 wafers is (1000\times\operatorname{Cost}/n). The no-review comparator incurs (100\times(TP+FN)), and utility is no-review cost minus selected-policy cost. These are dimensionless scenario units, not currency, profit, or fab-approved economic estimates. Under these coefficients each detected fail saves 98 units and each false alarm costs 7, so a review policy breaks even only when at least 6.7% (7/105) of reviewed wafers are fails. With test prevalence between 2.4% and 9.0%, positive utility requires the reviewed set to be enriched roughly 0.7 to 2.8 times relative to random review, depending on the window.

Review rate is ((TP+FP)/n); false alarms per detected fail is (FP/TP); number needed to inspect is ((TP+FP)/TP). Ratios are undefined when no fail is detected. Ranking metrics include precision, recall, and lift within the top 5%, 10%, and 20% of scores.

### 4.6 Outcomes and statistical analysis

The temporal confirmatory endpoint is cost per 1,000 wafers versus the training-prevalence/no-review baseline. A paired block bootstrap with circular wrap-around uses 2,000 iterations, block length 25, and the 767 unique chronologically ordered test rows; the per-row estimand is the difference in cost between the selected action and no review, so the reported effect is pooled over rows and not an average of window means. Confidence intervals are basic (reverse-percentile) bootstrap intervals and *p*-values come from the centred bootstrap distribution. The block length was fixed in the configuration before the formal run; a post hoc sensitivity analysis over other block lengths is reported in Section 5.6. Secondary temporal endpoints are Brier score and log loss; Holm correction is applied across them. AP, PR-AUC, recall, precision, calibration diagnostics, and top-fraction metrics are descriptive.

The nested-CV confirmatory endpoint is cost per sample for the selected procedure versus the pre-specified baseline. Corrected resampled paired inference uses the five outer-fold pairs and the variance correction 1/n + mean(n_test/n_train), which equals 0.2 + 0.25 = 0.45 here. AP, recall, Brier skill, and log loss are Holm-adjusted exploratory secondary endpoints. Other metrics are descriptive. Effect estimates are always selected procedure minus comparator.

AP is reported separately from trapezoidal PR-AUC. The AP reference for an uninformative ranking is the fail prevalence; it is not treated as a fitted model. Calibration comparators use the training prevalence assigned to every test row.

## 5. Results

### 5.1 Temporal primary analysis

The selected model, imbalance strategy, calibration choice, and threshold vary across windows.

| Window | Test rows (fails) | Selected procedure | Threshold | TP / FP / FN | Recall | Precision | AP | Cost/1,000 | No-review cost/1,000 | Review rate |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 200 (7) | Logistic regression, class weight, no calibration | 0.958450 | 0 / 5 / 7 | 0.000 | 0.000 | 0.094 | 3,675.0 | 3,500.0 | 0.025 |
| 1 | 200 (6) | Random forest, class weight, sigmoid | 0.107692 | 0 / 5 / 6 | 0.000 | 0.000 | 0.067 | 3,175.0 | 3,000.0 | 0.025 |
| 2 | 200 (18) | Random forest, no resampling, no calibration | 0.116530 | 0 / 18 / 18 | 0.000 | 0.000 | 0.092 | 9,630.0 | 9,000.0 | 0.090 |
| 3 | 167 (4) | Logistic regression, no resampling, no calibration | 0.085545 | 2 / 16 / 2 | 0.500 | 0.111 | 0.174 | 1,892.2 | 2,395.2 | 0.108 |
| Window mean | -- | -- | -- | -- | 0.125 | 0.028 | 0.107 | 4,593.1 | 4,473.8 | 0.062 |
| Pooled rows | 767 (35) | -- | -- | 2 / 44 / 33 | 0.057 | 0.043 | -- | 4,709.3 | 4,563.2 | 0.060 |

The window mean and the pooled figure differ because the last window has 167 rows instead of 200. The window-mean cost difference is +119.3 units per 1,000 wafers; the pooled difference, which is the confirmatory estimand, is +146.0. The selection step itself was unstable: of the 32 candidate-by-window threshold selections on validation data, 13 chose the no-positive sentinel, that is, a policy of reviewing nothing.

Three of four selected thresholds detected no fail. Pooling the non-overlapping test counts gives 2 true positives, 44 false positives, and 33 false negatives: pooled recall 0.057, pooled precision 0.043, review rate 0.060, 22 false alarms per detected fail, and 23 inspections per detected fail. The formal across-window mean of `false_alarms_per_detected_fail` is 8.0, but it is based only on window 3 because the ratio is undefined in the three zero-detection windows. It should not be interpreted as an overall operating burden.

Mean top-20% recall was 0.302 with mean lift 1.497, but the mean hides opposite behaviour across windows: top-20% lift was 2.14, 0.83, 0.56, and 2.46. Window-specific AP against that window's own prevalence was 0.094 versus 0.035, 0.067 versus 0.030, 0.092 versus 0.090, and 0.174 versus 0.024, and window 2 showed no discrimination (ROC-AUC 0.507). Ranking was therefore better than random in two of the four windows and not in the other two.

![Temporal precision-recall curves](figures/research_v3_temporal_pr_curves.png)

The review-capacity analysis does not reveal a stable positive-utility region. At the pre-specified 20% capacity, mean utility relative to no review is negative (-304.4 units per 1,000 wafers), with wide variation across windows. Mean utility is slightly positive at 5% capacity (+62.9) and near zero at 10% (+5.0), but window 2 is negative at both, so these small positive means are not a stable operating region.

![Temporal review-capacity utility](figures/research_v3_temporal_capacity_utility.png)

### 5.2 Temporal calibration and drift

Mean Brier score was 0.0670 compared with 0.0446 for the training-prevalence comparator; mean Brier skill was -0.567. Mean log loss was 0.2819 versus 0.1960. Brier skill by window was -2.195, 0.012, -0.055, and -0.029, so the mean is dominated by window 0. In that window the selected candidate was a class-weighted logistic model without calibration; class weighting inflates minority-class scores by design (median test score 0.136, 90th percentile 0.639, against a test fail rate of 3.5%), and the training fail rate (10.5%) was three times the test rate. Its calibrated twin had identical validation cost, false negatives, and AP, because the calibration map preserves the order of the scores (Section 5.6), so the choice between the two was made by the final candidate-ID tie-breaker rather than by any property of the scores. In window 1, the only window in which a calibrated candidate was selected, all 200 calibrated test scores lay between 0.068 and 0.126, which illustrates the compression produced by the penalised calibrator. The pooled reliability plot shows large departures from the identity line, particularly in the highest score bin, which consists mainly of window-0 scores.

![Temporal calibration](figures/research_v3_temporal_calibration.png)

Test fail prevalence varied from 2.40% to 9.00%. Mean feature population stability index (PSI) ranged from 0.534 to 0.804 across test windows, while maximum feature PSI ranged from 5.770 to 9.149. PSI is a descriptive drift signal rather than a hypothesis test, but it documents substantial distribution differences relative to each expanding training segment.

![Temporal prevalence and feature drift](figures/research_v3_temporal_drift.png)

### 5.3 Temporal inference

| Endpoint | Effect | 95% CI | Raw *p* | Holm-adjusted *p* | Direction |
| --- | ---: | ---: | ---: | ---: | --- |
| Cost per 1,000 wafers (primary) | +146.023 | [-118.644, 474.576] | 0.3413 | 0.3413 | Worse; not supported |
| Brier score (secondary) | +0.023388 | [0.004148, 0.038845] | 0.0130 | 0.0260 | Worse; supported as exploratory secondary evidence |
| Log loss (secondary) | +0.088170 | [-0.002277, 0.152167] | 0.0295 | 0.0295 | Worse direction; CI includes zero |

The primary interval includes zero and the point estimate favors the no-review baseline. The interval excludes cost reductions larger than about 119 units per 1,000 wafers but is compatible with increases of up to about 475; with 35 test fails the analysis cannot establish equivalence, only the absence of evidence for benefit. For log loss, the basic bootstrap CI and bootstrap-derived *p*-value sit on opposite sides of a conventional 0.05 threshold; no binary significance claim is made. The substantive interpretation is that the scores selected by this procedure were not more accurate as probabilities than a constant training-prevalence estimate; Section 5.2 shows that this is driven mainly by one window and by the selection rule. Section 5.6 reports how these intervals change with the bootstrap block length.

### 5.4 Random nested-CV secondary analysis

| Metric | Selected procedure | Pre-specified baseline | Difference |
| --- | ---: | ---: | ---: |
| Cost per sample | 3.526 | 3.972 | -0.446 |
| Recall | 0.837 | 0.884 | -0.047 |
| Precision | 0.104 | 0.084 | +0.020 |
| AP | 0.194 | 0.136 | +0.058 |
| Trapezoidal PR-AUC | 0.198 | 0.142 | +0.056 |
| ROC-AUC | 0.730 | 0.657 | +0.073 |
| Brier score | 0.0686 | 0.0714 | -0.0028 |
| Brier skill | -0.106 | -0.153 | +0.047 |
| Log loss | 0.254 | 0.281 | -0.027 |
| Recall at top 20% | 0.470 | 0.395 | +0.075 |

Both procedures have negative mean Brier skill relative to their fold-specific prevalence baselines. The selected procedure improves ranking and cost descriptively but sacrifices recall relative to the low-threshold logistic baseline. Both operating points review a large share of wafers, because the nested-CV cost has no review charge and no review cap: across the five outer folds the selected thresholds flagged 45.5%, 64.3%, 63.3%, 55.9%, and 42.8% of test wafers (mean 54.4%), and the baseline flagged 79.3%, 57.3%, 67.4%, 75.1%, and 70.9% (mean 70.0%). The recall values in this table are therefore not comparable with the temporal results, which were obtained under a 20% review cap.

![Nested-CV cumulative gain and lift](figures/research_v3_nested_gain_lift.png)

Selection was unstable: random forest was chosen in three outer folds and XGBoost in two, but no candidate ID repeated. The five selections differ in feature count, imbalance strategy, calibration, and/or hyperparameters. Accordingly, “selected procedure” denotes the pre-specified selection algorithm, not one universally best fitted configuration.

### 5.5 Nested-CV inference

| Endpoint | Effect | 95% CI | Raw *p* | Holm-adjusted *p* | Direction |
| --- | ---: | ---: | ---: | ---: | --- |
| Cost per sample (primary) | -0.446 | [-1.252, 0.360] | 0.1991 | 0.1991 | Favorable; not supported |
| AP (secondary) | +0.058 | [-0.069, 0.185] | 0.2713 | 1.0000 | Favorable; not supported |
| Recall (secondary) | -0.047 | [-0.349, 0.254] | 0.6865 | 1.0000 | Unfavorable; not supported |
| Brier skill (secondary) | +0.047 | [-0.468, 0.561] | 0.8137 | 1.0000 | Favorable; not supported |
| Log loss (secondary) | -0.027 | [-0.097, 0.042] | 0.3389 | 1.0000 | Favorable; not supported |

The secondary random-split analysis therefore supplies hypotheses and descriptive contrasts, not confirmation that the searched procedure outperforms the baseline.

### 5.6 Post hoc exploratory analyses

The four analyses in this subsection were designed after every formal result had been seen, including each window's test outcome, so they are not blinded. To limit selective reporting, their candidates, seeds, block lengths, reported quantities, and the sentence that would describe each outcome were written down before any of them was run (`docs/exploratory_analysis_plan.md`). Seven deviations from that plan are recorded in its Section 8; none changed a candidate, a seed, or a reading rule. The analyses do not modify the confirmatory results in Sections 5.1 to 5.5, report effect sizes and descriptive intervals only, and make no significance claims. All of them were run from clean commits, and their outputs are in `results/research_v3/` directories whose names begin with `exploratory_`.

**E1: fixed candidates.** E1 asks whether re-selecting the candidate in every window contributed to the temporal result. The eight-candidate search was replaced by a single fixed candidate, so that only the threshold was chosen on each validation segment; everything else was unchanged. The two candidates came from defaults that existed before the formal runs: the nested-CV logistic baseline (80 features, no resampling, no calibration) and the default random forest of Section 4.3 with the same settings. The logistic candidate is also the configuration that the formal procedure selected in window 3, which was known when the plan was written.

| Procedure | Pooled TP / FP / FN | Cost/1,000 | Difference vs no review | Descriptive 95% interval | Cost/1,000 in windows 0 / 1 / 2 / 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Formal selection (Section 5.1) | 2 / 44 / 33 | 4,709.3 | +146.0 | [-118.6, 474.6] | 3,675.0 / 3,175.0 / 9,630.0 / 1,892.2 |
| Fixed logistic regression | 2 / 29 / 33 | 4,572.4 | +9.1 | [-246.4, 328.6] | 3,675.0 / 3,245.0 / 9,035.0 / 1,892.2 |
| Fixed random forest | 3 / 54 / 32 | 4,672.8 | +109.5 | [-273.8, 538.5] | 3,010.0 / 3,210.0 / 9,035.0 / 3,191.6 |

*Table 5.6a. E1. All three rows are evaluated on the same 767 test rows, whose no-review cost is 4,563.2 per 1,000 wafers.*

Both fixed candidates had a lower pooled cost than the formal selection, and the fixed logistic candidate was no worse in three of four windows, which meets the pre-written condition for describing the result as consistent with re-selection being one contributor. The difference is small in substance. The fixed logistic candidate detected the same two fails as the formal procedure and differed from it only by 15 fewer false alarms (17 fewer in window 2, 2 more in window 1); two of its three no-worse windows are exact ties, and in window 3 it is the same configuration. Neither fixed candidate cost less than reviewing nothing (+9.1 and +109.5), and both descriptive intervals include zero, so neither result indicates a benefit. In two of the four windows, each fixed candidate's validation-optimal action was to review nothing; the frozen threshold, which lies just above the highest validation score, still flagged one to seven test wafers. Relative to the fixed logistic candidate, re-selection therefore added false-alarm cost; the fixed random forest instead raised more false alarms than the formal procedure (54 versus 44) and detected one more fail. Neither fixed candidate detected more than 3 of the 35 test fails, so re-selection does not explain why so few future fails were detected.

**E2: calibration method.** The sigmoid calibrator in the formal runs is L2-penalised (Section 4.1). E2 refitted both fixed candidates with that calibrator and with an otherwise identical unpenalised logistic calibrator, which gives two models with three calibration choices each.

| Model | Calibration | Median within-window test-score range | Brier skill in windows 0 / 1 / 2 / 3 |
| --- | --- | ---: | ---: |
| Logistic regression | None | 0.8918 | -0.151 / -0.526 / -0.161 / -0.029 |
| Logistic regression | Penalised sigmoid | 0.1412 | 0.018 / -0.012 / -0.012 / 0.049 |
| Logistic regression | Unpenalised | 0.2240 | 0.024 / -0.022 / -0.021 / 0.068 |
| Random forest | None | 0.4445 | -0.143 / -0.083 / -0.052 / -0.055 |
| Random forest | Penalised sigmoid | 0.0925 | 0.009 / 0.001 / -0.006 / 0.011 |
| Random forest | Unpenalised | 0.3951 | -0.017 / -0.002 / -0.031 / -0.042 |

*Table 5.6b. E2. For a given model, TP / FP / FN were identical under all three calibration choices in every window.*

The penalty compressed the calibrated scores. The median score range under the unpenalised calibrator was 1.59 times that under the penalised calibrator for logistic regression and 4.27 times for the random forest; only the latter reaches the pre-specified factor of 2 for describing the compression as marked. Calibration did not change any decision: for a given model, all three choices produced the same TP / FP / FN in every window. This is expected rather than coincidental. Both calibrators are logistic functions of the raw score, which are increasing whenever the fitted slope is positive. The slope is not constrained, but it was positive in every window here: the calibrated and uncalibrated test scores have exactly the same order. The calibrators therefore keep the order of the validation and test scores, and a threshold chosen among the unique validation scores then flags the same wafers. Calibration did change the probability scale. Uncalibrated scores had negative Brier skill in every window, and both calibrated versions were close to the prevalence comparator. The penalised version had the higher Brier skill in all four random-forest windows and in two of the four logistic windows; this is a description, consistent with shrinkage toward the base rate helping the Brier score when the ranking signal is weak. The penalty therefore affects the probabilities discussed in Section 5.2, but not the decisions or the primary cost endpoint.

The same property explains two features of the formal eight-candidate search, which can be read from its validation records. First, each calibrated logistic candidate had exactly the same validation cost, false negatives, and AP as its uncalibrated twin in every window, so in windows 0 and 3 the uncalibrated twin was chosen by the final candidate-ID tie-breaker. Second, each candidate is fitted with its own random seed (the configured seed plus 100 times the window index plus the candidate index), so a calibrated random forest and its uncalibrated twin are different forests. Provided the fitted calibration slope is positive, as it was in every E2 run, calibration does not change which validation wafers are flagged, so any difference in their validation cost comes from the different seeds. For example, the random forest with class weight and sigmoid calibration selected in window 1 had a validation cost of 448, while its uncalibrated twin had 553.

**E3: shuffled row order.** Table 6.1 lists four differences between the protocols besides the split. E3 removes only the chronological order: before windowing, the rows were permuted with each of 20 pre-specified seeds, and the window sizes, cost, review cap, comparator, eight candidates, and threshold rule were left as in the primary protocol. Each window therefore became a random partition of the data. As a check that the shuffle removed the drift, the mean feature PSI of the shuffled test windows ranged from 0.051 to 0.084, against 0.534 to 0.804 in chronological order.

With shuffled order, the procedure cost less than no review in all 20 runs. The pooled difference ranged from -2,245.1 to -565.8 units per 1,000 wafers (median -1,181.9; quartiles -1,533.2 and -937.7), and the chronological result (+146.0) was higher than all 20. This meets the pre-written condition for describing the result as consistent with chronological structure being one reason for the poor temporal result. Two features limit the comparison. First, the 20 runs use the same 1,567 rows and overlap heavily, so they are not independent replicates and no test is performed. Second, shuffling changes prevalence as well as order. The evaluated rows had a fail prevalence of 4.8% to 7.6% (no-review cost 4,824.0 to 7,561.9 per 1,000 wafers) against 4.6% in chronological order, and the shuffled training segments had fail rates of 5.0% to 8.4%, whereas the chronological training fail rate fell from 10.5% to 6.8% and exceeded the test fail rate in three of four windows. A higher prevalence makes review easier to justify under the break-even condition of Section 4.5. As a descriptive adjustment that was not pre-specified, the fail rate among reviewed wafers divided by the fail rate among all evaluated wafers (the lift of the reviewed set) was 1.50 to 2.95 in the shuffled runs (median 2.09) and 0.95 in chronological order. The contrast is therefore not explained by the prevalence level alone. E3 cannot, however, separate prevalence shift from feature drift, and in the shuffled design the training data can come from later dates than the test data, as in random cross-validation.

**E4: bootstrap block length.** The primary inference of Section 5.3 was recomputed from the formal test predictions with block lengths of 1, 5, 10, 25, 50, and 100 rows.

| Block length | Cost/1,000: 95% CI | Raw *p* | Brier: 95% CI | Holm *p* | Log loss: 95% CI | Holm *p* |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | [-164.3, 584.1] | 0.4458 | [0.0135, 0.0327] | 0.0010 | [0.0392, 0.1318] | 0.0020 |
| 5 | [-164.3, 538.7] | 0.4078 | [0.0082, 0.0362] | 0.0040 | [0.0120, 0.1443] | 0.0150 |
| 10 | [-146.3, 529.3] | 0.4018 | [0.0053, 0.0380] | 0.0120 | [0.0039, 0.1506] | 0.0215 |
| 25 (pre-specified) | [-118.6, 474.6] | 0.3413 | [0.0041, 0.0388] | 0.0260 | [-0.0023, 0.1522] | 0.0295 |
| 50 | [-118.6, 447.2] | 0.3123 | [-0.0010, 0.0421] | 0.0580 | [-0.0147, 0.1591] | 0.0580 |
| 100 | [-100.4, 401.6] | 0.2519 | [-0.0054, 0.0447] | 0.1009 | [-0.0170, 0.1615] | 0.1009 |

*Table 5.6c. E4. The effect estimates do not depend on the block length (+146.023, +0.023388, and +0.088170). At block length 25 the log-loss upper limit is 0.152179 rather than the 0.152167 in Table 5.3: the inference code now orders rows with identical timestamps by source row, which changes only this value.*

The primary interval included zero at every block length, which meets the pre-written condition for describing the primary conclusion as insensitive to the block length. The two secondary endpoints were more sensitive. The Brier-score interval excluded zero for block lengths up to 25 but not at 50 or 100, and the log-loss interval excluded zero only for block lengths up to 10. Section 5.3 remains based on the pre-specified length of 25, but its exploratory secondary statement about the Brier score depends on how much serial dependence is assumed.

Taken together, and without any significance claim, the four analyses fit the following reading. Compared with a fixed logistic candidate, re-selection in every window added false-alarm cost, and neither fixed candidate recovered the missing detections (E1). The penalised calibrator changed the probability scale but not the decisions (E2). Under the same cost, cap, and candidates, random ordering produced cost reductions that chronological ordering did not (E3). The primary conclusion does not depend on the block length (E4). None of the analyses identifies why the chronological signal was weak, and none changes the confirmatory results.

## 6. Discussion

The primary finding is failure to demonstrate temporal cost benefit: only 2 of 35 future fails are detected, the selected scores are not usable as probabilities, and model and threshold choices change across windows. Random nested-CV shows favourable descriptive directions, but the two protocols differ in more than split design (Table 6.1), so the difference between them cannot be attributed to chronological ordering alone.

| Design element | Temporal primary | Nested-CV secondary |
| --- | --- | --- |
| Split | Expanding chronological windows | Stratified random folds |
| Cost | 100 FN + 2 (TP + FP) + 5 FP | 100 FN + 5 FP |
| Review cap | 20% of validation rows | None |
| Comparator | No review | Fixed logistic regression |
| Candidates | 8 | 56 |

*Table 6.1. Differences between the two protocols.* Separating these factors requires a random-split run under the temporal cost, cap, and search space. The post hoc E3 analysis (Section 5.6) is such a run: under random order the procedure cost less than no review in all 20 shuffles. That contrast is consistent with chronological structure contributing to the temporal result, but it is descriptive and does not separate prevalence shift from feature drift.

The result does not imply that all SECOM modelling is futile. Temporal AP and top-20% lift are above their random-ranking references in two of four windows, suggesting ordering information that is present but not consistent over time. It does imply that ranking, probability estimation, and action selection must not be conflated. A score can rank better than random while being poorly calibrated, and a validation-optimal threshold can fail when prevalence and feature distributions move.

The capacity curve also clarifies the operational trade-off. Reviewing more wafers can recover more failures, but review and overkill costs grow rapidly; the mean utility at the 20% cap is negative. Because the cost coefficients are illustrative, the curve should be used for sensitivity analysis rather than as a recommended policy.

Nested-CV remains useful as a secondary diagnostic. It shows that the full selection procedure can reduce mean random-fold cost and improve ranking metrics relative to a fixed logistic baseline. However, the confirmatory interval crosses zero, all adjusted secondary comparisons are unsupported, and five different candidates are selected. Referring to one “best model” would therefore misstate what was evaluated.

## 7. Limitations

- SECOM is one small public dataset with 104 fails and no external product, tool, chamber, recipe, or fab validation. A post hoc search for a second public dataset with wafer-level pass/fail labels and a recoverable time order found none. The closest candidate, a semiconductor front-end equipment sensor dataset (Pleschberger et al., 2020), labels every wafer but records only time steps within each process run, so it cannot support a chronological evaluation.
- The four temporal windows contain only 4 to 18 fails each; threshold metrics are discrete and unstable. Validation segments contain 6 to 18 fails, so threshold and candidate selection are themselves noisy.
- The temporal and nested-CV protocols differ in cost function, review cap, comparator, and search space as well as split design; their results are not a controlled comparison.
- The sigmoid calibrator is L2-penalised and fitted to raw scores. A post hoc comparison with an unpenalised calibrator (Section 5.6, E2) found identical decisions but different probability scales; it covered two fixed candidates, not the full search.
- Candidate selection ignores calibration, so the secondary Brier and log-loss endpoints partly measure the selection rule rather than temporal shift. Calibrated logistic candidates tie exactly with their uncalibrated twins and are separated only by candidate ID.
- In the temporal search, calibrated and uncalibrated random-forest candidates receive different random seeds, so the contrast between them mixes calibration with forest randomness.
- The temporal test model is fitted on the training segment only and is not refitted on training plus validation data.
- The bootstrap block length (25) is a pre-specified assumption. A post hoc sensitivity analysis (Section 5.6, E4) left the primary conclusion unchanged, but the Brier-score interval included zero at block lengths of 50 and 100.
- The analyses in Section 5.6 were designed after the formal results were seen. Their specifications were fixed before they were run, but they are not blinded and carry no confirmatory weight.
- The released features are anonymous. Feature importance or attribution cannot establish physical or causal root cause.
- Timestamps provide order but not the full operational context needed to diagnose why drift occurred.
- The temporal cost coefficients and 20% review cap are scenario assumptions, not approved manufacturing economics.
- The temporal search contains only logistic regression and random forest; the broader nested search is secondary and still limited.
- The five outer folds provide low-power corrected inference and only one repeated-CV cycle.
- PSI can flag distribution change but does not identify causal mechanisms or guarantee performance degradation.
- Pooled calibration combines candidates selected in different windows; it is a workflow-level diagnostic, not a calibration curve for one fixed model.
- The formal runs record a dirty Git worktree. Exact configurations, environment packages, raw-data hashes, output manifests, and the run commit SHA are preserved, and a later rerun from clean commits reproduced every reported value (Section 8), but the formal directories themselves still carry the dirty flag.
- Formal SHAP results are not currently present, and this manuscript does not report SHAP rankings. Even if added later, anonymous-feature SHAP values would be model associations rather than causal evidence.

## 8. Reproducibility and Artifact Boundaries

The primary formal outputs are in `results/research_v3/temporal_formal/`; secondary outputs are in `results/research_v3/formal/`. Each directory contains a resolved configuration, full run provenance, and a SHA-256 output manifest. The temporal resolved-config hash is `2b289979493f1938c683ed4bec9f37e09991c8919330defa249b7c34a230dff1`; the nested-CV hash is `1a375635c060bb35827429dae6f4d06478148524e2953290dbeacd2b87a3e778`. Both formal runs record Git SHA `0f5af2c1c66c7349a14a1b2742806b2b7d43d647`. They were executed on CPython 3.9.25 with scikit-learn 1.2.2, imbalanced-learn 0.10.1, XGBoost 1.7.6, NumPy 1.23.5, pandas 1.5.3, and SciPy 1.10.1; the full package list is in each `run_provenance.json`. The temporal run took about 2 minutes and the nested-CV run about 2 hours on a 16-thread desktop CPU.

Both protocols were rerun from clean commits (`97881b8` for the temporal protocol and `ba66933` for nested-CV; `git_dirty=false`) in the same environment, with configurations that differ from the formal ones only in the output directory. The outputs are in `results/research_v3/temporal_formal_clean/` and `results/research_v3/formal_clean/`. Every value reported in this manuscript was reproduced exactly, including all endpoint effects, intervals, *p*-values, and the per-window and per-fold selections and counts. The remaining differences were of two kinds. Random-forest and gradient-boosting scores differed by at most about 1e-16, because the trees' outputs are summed across threads in a non-fixed order. The calibration intercept and slope, which the pipeline refits on nearly constant test scores, changed by about 1e-5 in temporal window 1, and for nested fold 0 the fit did not converge in the rerun. These two calibration diagnostics are therefore not reported. The original formal directories remain the cited source, because the tables, figures, and post hoc comparisons were generated from them and every reported value is identical in the reruns; the clean directories serve as an archival confirmation.

Manuscript figures are generated outside the formal directories by `scripts/generate_research_v3_manuscript_assets.py`, which validates both manifests before reading any CSV. `docs/research_v3_verified_results_summary.md` is a generated audit digest. The values in Section 5.6 are tabulated from the exploratory directories by `scripts/summarize_exploratory_results.py` in `docs/exploratory_results_summary.md`. Legacy Streamlit/PyCaret artifacts and research_v2 values are not used in this manuscript.

## 9. Conclusion

This study provides a leakage-safe, cost-sensitive SECOM benchmark with chronological primary validation and random nested-CV secondary analysis. The temporal stress test does not demonstrate a cost advantage over a prevalence-only/no-review baseline and reveals poor future-window detection and calibration. Random nested-CV contains favorable descriptive ranking and cost directions, but uncertainty, multiplicity adjustment, and selection instability preclude a superiority claim.

The defensible conclusion is procedural: chronological validation, explicit selection boundaries, cost and capacity reporting, calibration baselines, and dependence-aware inference expose weaknesses in this workflow that a single random-split summary would not show. The artifacts support reproducible benchmarking; they do not establish production readiness, fab-wide generalization, state-of-the-art performance, or causal process diagnosis.

## References

- Chen, C., Liaw, A., and Breiman, L. (2004). [Using Random Forest to Learn Imbalanced Data](https://statistics.berkeley.edu/tech-reports/666). UC Berkeley Statistics Technical Report 666.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., and Kegelmeyer, W. P. (2002). [SMOTE: Synthetic Minority Over-sampling Technique](https://doi.org/10.1613/jair.953). *Journal of Artificial Intelligence Research*, 16, 321-357.
- Farrag, A., Ghali, M.-K., and Jin, Y. (2024). [Rare Class Prediction Model for Smart Industry in Semiconductor Manufacturing](https://arxiv.org/abs/2406.04533). arXiv:2406.04533.
- He, H., Bai, Y., Garcia, E. A., and Li, S. (2008). [ADASYN: Adaptive Synthetic Sampling Approach for Imbalanced Learning](https://doi.org/10.1109/IJCNN.2008.4633969). IJCNN 2008, 1322-1328.
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6, 65-70.
- Kapoor, S. and Narayanan, A. (2023). [Leakage and the Reproducibility Crisis in Machine-Learning-Based Science](https://doi.org/10.1016/j.patter.2023.100804). *Patterns*, 4(9), 100804. Preprint: arXiv:2207.07048.
- Künsch, H. R. (1989). [The Jackknife and the Bootstrap for General Stationary Observations](https://doi.org/10.1214/aos/1176347265). *The Annals of Statistics*, 17(3), 1217-1241.
- Liu, X.-Y., Wu, J., and Zhou, Z.-H. (2009). [Exploratory Undersampling for Class-Imbalance Learning](https://doi.org/10.1109/TSMCB.2008.2007853). *IEEE Transactions on Systems, Man, and Cybernetics, Part B*, 39(2), 539-550.
- McCann, M. and Johnston, A. (2008). [SECOM Dataset](https://archive.ics.uci.edu/dataset/179/secom). UCI Machine Learning Repository. DOI: 10.24432/C54305.
- Nadeau, C. and Bengio, Y. (2003). [Inference for the Generalization Error](https://doi.org/10.1023/A:1024068626366). *Machine Learning*, 52(3), 239-281.
- Niculescu-Mizil, A. and Caruana, R. (2005). [Predicting Good Probabilities with Supervised Learning](https://doi.org/10.1145/1102351.1102430). ICML 2005, 625-632.
- Pleschberger, M., Zernig, A., and Kaestner, A. (2020). [Equipment Sensor Data from Semiconductor Frontend Production](https://doi.org/10.5281/zenodo.4322353). Zenodo. DOI: 10.5281/zenodo.4322353.
- Saito, T. and Rehmsmeier, M. (2015). [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://doi.org/10.1371/journal.pone.0118432). *PLOS ONE*, 10(3), e0118432.
- Turney, P. D. (1995). [Data Engineering for the Analysis of Semiconductor Manufacturing Data](https://arxiv.org/abs/cs/0212040). *Proceedings of the IJCAI-95 Workshop on Data Engineering for Inductive Learning*, Montreal, Quebec, 50-59. arXiv:cs/0212040.
- Zadrozny, B. and Elkan, C. (2002). [Transforming Classifier Scores into Accurate Multiclass Probability Estimates](https://doi.org/10.1145/775047.775151). KDD 2002, 694-699.
- Zadrozny, B., Langford, J., and Abe, N. (2003). [Cost-Sensitive Learning by Cost-Proportionate Example Weighting](https://doi.org/10.1109/ICDM.2003.1250950). ICDM 2003, 435-442.
- Zhai, W., Shi, X., Wong, Y. D., Han, Q., and Chen, L. (2024). [Explainable AutoML (xAutoML) with Adaptive Modeling for Yield Enhancement in Semiconductor Smart Manufacturing](https://arxiv.org/abs/2403.12381). arXiv:2403.12381.
- Zhou, B., Pan, J., Sivan, M., Thean, A. V.-Y., and Senthilnath, J. (2023). [Quantile Online Learning for Semiconductor Failure Analysis](https://doi.org/10.1109/ICASSP49357.2023.10097116). ICASSP 2023, 1-5; author manuscript at arXiv:2303.07062.
