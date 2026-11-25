import math

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit
from sklearn.metrics import (
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    log_loss as sklearn_log_loss,
    matthews_corrcoef,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)


def threshold_values(threshold_config):
    start = float(threshold_config.get("start", 0.05))
    stop = float(threshold_config.get("stop", 0.95))
    step = float(threshold_config.get("step", 0.05))
    if step <= 0.0 or stop < start:
        raise ValueError("Threshold grid requires step > 0 and stop >= start.")
    count = int(round((stop - start) / step)) + 1
    return np.round(np.linspace(start, stop, count), 12)


def threshold_candidates(scores, threshold_config):
    """Return auditable threshold candidates for a validation score vector.

    ``unique_scores`` evaluates every decision breakpoint induced by the observed
    validation scores, plus a sentinel immediately above the maximum score so
    that the no-positive action is evaluated. A grid remains available for
    legacy/sensitivity work, but research_v3 configs use unique breakpoints.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("Threshold selection requires a non-empty one-dimensional score vector.")
    if not np.isfinite(scores).all():
        raise ValueError("Threshold selection scores must all be finite.")

    method = threshold_config.get("method", "unique_scores")
    if method == "unique_scores":
        values = np.unique(scores)
        if bool(threshold_config.get("include_no_positive", True)):
            values = np.append(values, np.nextafter(values[-1], np.inf))
        return np.unique(values.astype(float))
    if method == "grid":
        values = threshold_values(threshold_config)
        max_step = float(threshold_config.get("max_step", 0.01))
        step = float(threshold_config.get("step", 0.05))
        if step > max_step + 1e-15:
            raise ValueError(
                f"Threshold grid step {step:g} is too coarse for research_v3; "
                f"use unique_scores or step <= {max_step:g}."
            )
        return np.unique(values.astype(float))
    raise ValueError(f"Unsupported threshold search method: {method}")


def safe_auc(metric_func, y_true, scores):
    try:
        return float(metric_func(y_true, scores))
    except ValueError:
        return float("nan")


def precision_recall_auc(y_true, scores):
    """Trapezoidal area under the precision-recall curve, distinct from AP."""
    try:
        precision, recall, _ = precision_recall_curve(y_true, scores)
        order = np.argsort(recall, kind="mergesort")
        return float(auc(recall[order], precision[order]))
    except ValueError:
        return float("nan")


def score_at_threshold(y_true, scores, threshold, fn_cost=100, fp_cost=5):
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    positives = tp + fn
    false_negative_rate = fn / positives if positives else 0.0
    cost_score = fn_cost * fn + fp_cost * fp

    return {
        "threshold": float(threshold),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f2_score": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "average_precision": safe_auc(average_precision_score, y_true, scores),
        "pr_auc": precision_recall_auc(y_true, scores),
        "roc_auc": safe_auc(roc_auc_score, y_true, scores),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "false_negative_rate": false_negative_rate,
        "cost_score": int(cost_score),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def sweep_thresholds(y_true, scores, thresholds, fn_cost=100, fp_cost=5):
    return [
        score_at_threshold(y_true, scores, threshold, fn_cost=fn_cost, fp_cost=fp_cost)
        for threshold in thresholds
    ]


def choose_best_threshold(sweep_rows):
    frame = pd.DataFrame(sweep_rows)
    frame = frame.sort_values(
        by=["cost_score", "false_negative_rate", "f2_score", "threshold"],
        ascending=[True, True, False, True],
    )
    return frame.iloc[0].to_dict()


def choose_threshold_by_metric(sweep_rows, metric_name, higher_is_better=True):
    frame = pd.DataFrame(sweep_rows)
    frame = frame.sort_values(
        by=[metric_name, "false_negative_rate", "cost_score", "threshold"],
        ascending=[not higher_is_better, True, True, True],
    )
    return frame.iloc[0].to_dict()


def select_threshold_on_validation(y_val, val_scores, thresholds, fn_cost=100, fp_cost=5):
    val_sweep = sweep_thresholds(y_val, val_scores, thresholds, fn_cost=fn_cost, fp_cost=fp_cost)
    return choose_best_threshold(val_sweep), val_sweep


def evaluate_selected_threshold_on_test(y_test, test_scores, selected_threshold, fn_cost=100, fp_cost=5):
    return score_at_threshold(
        y_test,
        test_scores,
        selected_threshold,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )


def recall_at_top_k(y_true, scores, top_fraction):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if y_true.sum() == 0:
        return 0.0
    top_n = max(1, math.ceil(len(y_true) * top_fraction))
    order = np.argsort(scores)[::-1][:top_n]
    return float(y_true[order].sum() / y_true.sum())


def ranking_metrics(y_true, scores):
    return {
        "recall_at_top_5_percent": recall_at_top_k(y_true, scores, 0.05),
        "recall_at_top_10_percent": recall_at_top_k(y_true, scores, 0.10),
        "recall_at_top_20_percent": recall_at_top_k(y_true, scores, 0.20),
    }


def cumulative_gain_rows(y_true, scores, percentiles=None):
    if percentiles is None:
        percentiles = range(1, 101)

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    total_fails = y_true.sum()
    order = np.argsort(scores)[::-1]
    rows = []
    for percentile in percentiles:
        top_n = max(1, math.ceil(len(y_true) * percentile / 100))
        found = y_true[order[:top_n]].sum()
        recall = float(found / total_fails) if total_fails else 0.0
        rows.append({"percentile": percentile, "cumulative_recall": recall})
    return rows


def brier_score(y_true, scores):
    return float(brier_score_loss(y_true, np.clip(scores, 0.0, 1.0)))


def probability_log_loss(y_true, scores):
    scores = np.clip(np.asarray(scores, dtype=float), 1e-15, 1.0 - 1e-15)
    return float(sklearn_log_loss(y_true, scores, labels=[0, 1]))


def calibration_intercept_slope(y_true, scores):
    """Estimate calibration-in-the-large and slope on the logit score scale."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.clip(np.asarray(scores, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y_true) == 0 or np.unique(y_true).size != 2:
        return float("nan"), float("nan")

    logits = np.log(scores / (1.0 - scores))
    if np.std(logits) <= 1e-12:
        prevalence = np.clip(y_true.mean(), 1e-6, 1.0 - 1e-6)
        return float(np.log(prevalence / (1.0 - prevalence))), float("nan")

    def objective(parameters):
        linear = parameters[0] + parameters[1] * logits
        probabilities = np.clip(expit(linear), 1e-15, 1.0 - 1e-15)
        return float(-np.sum(y_true * np.log(probabilities) + (1 - y_true) * np.log(1 - probabilities)))

    result = optimize.minimize(objective, np.array([0.0, 1.0]), method="BFGS")
    if not result.success or not np.isfinite(result.x).all():
        return float("nan"), float("nan")
    return float(result.x[0]), float(result.x[1])


def calibration_metrics(y_true, scores, baseline_prevalence):
    """Calibration metrics against a training-prevalence-only probability baseline."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    baseline_prevalence = float(np.clip(baseline_prevalence, 1e-15, 1.0 - 1e-15))
    baseline_scores = np.full(len(y_true), baseline_prevalence, dtype=float)
    model_brier = brier_score(y_true, scores)
    baseline_brier = brier_score(y_true, baseline_scores)
    intercept, slope = calibration_intercept_slope(y_true, scores)
    return {
        "brier_score": model_brier,
        "prevalence_baseline_brier_score": baseline_brier,
        "brier_skill_score": (
            float(1.0 - model_brier / baseline_brier)
            if baseline_brier > 0.0
            else float("nan")
        ),
        "log_loss": probability_log_loss(y_true, scores),
        "prevalence_baseline_log_loss": probability_log_loss(y_true, baseline_scores),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "prevalence_baseline_probability": baseline_prevalence,
    }


def calibration_bins(y_true, scores, n_bins=10):
    y_true = np.asarray(y_true)
    scores = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(scores, edges[1:-1], right=True)
    rows = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        rows.append(
            {
                "bin": bin_id + 1,
                "bin_lower": float(edges[bin_id]),
                "bin_upper": float(edges[bin_id + 1]),
                "count": count,
                "mean_predicted_probability": float(scores[mask].mean()) if count else float("nan"),
                "observed_fail_rate": float(y_true[mask].mean()) if count else float("nan"),
            }
        )
    return rows


def bootstrap_mean_ci(values, confidence=0.95, n_bootstrap=2000, random_state=123):
    values = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(values) == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"), "n": 0}
    if len(values) == 1:
        value = float(values[0])
        return {"mean": value, "std": 0.0, "ci_lower": value, "ci_upper": value, "n": 1}

    rng = np.random.default_rng(random_state)
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True)
    means = samples.mean(axis=1)
    alpha = 1.0 - confidence
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "ci_lower": float(np.quantile(means, alpha / 2.0)),
        "ci_upper": float(np.quantile(means, 1.0 - alpha / 2.0)),
        "n": int(len(values)),
    }


def paired_wilcoxon(best_values, baseline_values):
    paired = pd.concat(
        [
            pd.Series(best_values, dtype=float).rename("best"),
            pd.Series(baseline_values, dtype=float).rename("baseline"),
        ],
        axis=1,
    ).dropna()
    if paired.empty:
        return {"statistic": float("nan"), "p_value": float("nan"), "n_pairs": 0}

    differences = paired["best"] - paired["baseline"]
    if np.allclose(differences, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "n_pairs": int(len(paired))}

    statistic, p_value = stats.wilcoxon(paired["best"], paired["baseline"])
    return {"statistic": float(statistic), "p_value": float(p_value), "n_pairs": int(len(paired))}
