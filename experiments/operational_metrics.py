import math

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from experiments.metrics import score_at_threshold


def _safe_ratio(numerator, denominator):
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def action_outcome_utility(y_true, y_pred, costs):
    """Score review actions and outcomes under an explicit operational cost model."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    escape_cost = float(costs["escape_cost"])
    review_cost = float(costs["review_cost"])
    overkill_cost = float(costs["overkill_cost"])
    reviewed = int(tp + fp)
    detected = int(tp)
    total_cost = escape_cost * fn + review_cost * reviewed + overkill_cost * fp
    no_review_cost = escape_cost * (tp + fn)
    rows = len(y_true)

    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "reviewed_rows": reviewed,
        "detected_fails": detected,
        "operational_cost": float(total_cost),
        "cost_per_1000_wafers": float(total_cost * 1000.0 / rows),
        "no_review_cost": float(no_review_cost),
        "utility_vs_no_review": float(no_review_cost - total_cost),
        "utility_per_1000_wafers": float((no_review_cost - total_cost) * 1000.0 / rows),
        "review_rate": float(reviewed / rows),
        "false_alarms_per_detected_fail": _safe_ratio(fp, detected),
        "number_needed_to_inspect": _safe_ratio(reviewed, detected),
    }


def score_operational_threshold(y_true, scores, threshold, costs):
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= float(threshold)).astype(int)
    row = score_at_threshold(y_true, scores, threshold)
    row.update(action_outcome_utility(y_true, y_pred, costs))
    return row


def select_operational_threshold(
    y_true,
    scores,
    thresholds,
    costs,
    max_review_rate=None,
):
    rows = [
        score_operational_threshold(y_true, scores, threshold, costs)
        for threshold in thresholds
    ]
    frame = pd.DataFrame(rows)
    eligible = frame
    if max_review_rate is not None:
        eligible = frame[frame["review_rate"] <= float(max_review_rate) + 1e-12]
    capacity_fallback = eligible.empty
    if eligible.empty:
        eligible = frame.sort_values("review_rate", ascending=True).head(1)
    tie_columns = ["operational_cost", "fn", "review_rate"]
    selected = eligible.sort_values(
        ["operational_cost", "fn", "review_rate", "threshold"],
        ascending=[True, True, True, True],
    ).iloc[0]
    tied = np.ones(len(eligible), dtype=bool)
    for column in tie_columns:
        tied &= np.isclose(
            eligible[column].to_numpy(dtype=float),
            float(selected[column]),
            equal_nan=True,
        )
    threshold = float(selected["threshold"])
    lower_hit = np.isclose(threshold, float(frame["threshold"].min()))
    upper_hit = np.isclose(threshold, float(frame["threshold"].max()))
    output = selected.to_dict()
    output.update(
        {
            "threshold_candidate_count": int(len(frame)),
            "threshold_boundary_hit": bool(lower_hit or upper_hit),
            "threshold_boundary_side": (
                "both" if lower_hit and upper_hit else "lower" if lower_hit else "upper" if upper_hit else "none"
            ),
            "threshold_tie_count": int(tied.sum()),
            "threshold_tie_breaking": (
                "operational_cost:minimize -> fn:minimize -> "
                "review_rate:minimize -> threshold:minimize"
            ),
            "threshold_capacity_fallback": bool(capacity_fallback),
        }
    )
    return output, rows


def _top_action(y_true, scores, fraction):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError("Review fraction must be between 0 and 1.")
    reviewed = 0 if fraction == 0 else min(len(y_true), max(1, math.ceil(len(y_true) * fraction)))
    y_pred = np.zeros(len(y_true), dtype=int)
    if reviewed:
        order = np.argsort(-scores, kind="mergesort")[:reviewed]
        y_pred[order] = 1
        cutoff = float(scores[order[-1]])
    else:
        cutoff = float("inf")
    return y_pred, reviewed, cutoff


def metrics_at_top_fraction(y_true, scores, fraction):
    y_true = np.asarray(y_true, dtype=int)
    y_pred, reviewed, cutoff = _top_action(y_true, scores, fraction)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    positives = int(y_true.sum())
    prevalence = float(y_true.mean()) if len(y_true) else float("nan")
    precision = _safe_ratio(tp, reviewed)
    recall = _safe_ratio(tp, positives)
    lift = _safe_ratio(precision, prevalence)
    return {
        "top_fraction": float(fraction),
        "reviewed_rows": reviewed,
        "score_cutoff": cutoff,
        "precision": precision,
        "recall": recall,
        "lift": lift,
    }


def top_fraction_metrics(y_true, scores, fractions=(0.05, 0.10, 0.20)):
    output = {}
    for fraction in fractions:
        label = int(round(fraction * 100))
        row = metrics_at_top_fraction(y_true, scores, fraction)
        output[f"precision_at_top_{label}_percent"] = row["precision"]
        output[f"recall_at_top_{label}_percent"] = row["recall"]
        output[f"lift_at_top_{label}_percent"] = row["lift"]
    return output


def capacity_utility_rows(y_true, scores, capacities, costs):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    rows = []
    negatives = int((y_true == 0).sum())
    positives = int((y_true == 1).sum())
    for capacity in capacities:
        y_pred, reviewed, cutoff = _top_action(y_true, scores, float(capacity))
        row = action_outcome_utility(y_true, y_pred, costs)
        row.update(
            {
                "nominal_review_capacity": float(capacity),
                "actual_review_rate": float(reviewed / len(y_true)),
                "score_cutoff": cutoff,
                "true_positive_rate": _safe_ratio(row["tp"], positives),
                "false_positive_rate": _safe_ratio(row["fp"], negatives),
            }
        )
        rows.append(row)
    return rows


def expected_utility_per_1000(true_positive_rate, false_positive_rate, prevalence, costs):
    prevalence = float(prevalence)
    tp = 1000.0 * prevalence * float(true_positive_rate)
    fn = 1000.0 * prevalence * (1.0 - float(true_positive_rate))
    fp = 1000.0 * (1.0 - prevalence) * float(false_positive_rate)
    reviewed = tp + fp
    total_cost = (
        float(costs["escape_cost"]) * fn
        + float(costs["review_cost"]) * reviewed
        + float(costs["overkill_cost"]) * fp
    )
    no_review_cost = float(costs["escape_cost"]) * 1000.0 * prevalence
    precision = _safe_ratio(tp, reviewed)
    return {
        "expected_tp_per_1000": tp,
        "expected_fn_per_1000": fn,
        "expected_fp_per_1000": fp,
        "expected_reviews_per_1000": reviewed,
        "expected_review_rate": reviewed / 1000.0,
        "expected_precision": precision,
        "expected_cost_per_1000_wafers": total_cost,
        "expected_utility_per_1000_wafers": no_review_cost - total_cost,
    }


def joint_sensitivity_rows(capacity_rows, prevalences, cost_scenarios):
    rows = []
    for capacity_row in capacity_rows:
        tpr = capacity_row["true_positive_rate"]
        fpr = capacity_row["false_positive_rate"]
        if np.isnan(tpr):
            tpr = 0.0
        if np.isnan(fpr):
            fpr = 0.0
        for prevalence in prevalences:
            for scenario in cost_scenarios:
                costs = {
                    "escape_cost": scenario["escape_cost"],
                    "review_cost": scenario["review_cost"],
                    "overkill_cost": scenario["overkill_cost"],
                }
                row = {
                    "nominal_review_capacity": capacity_row["nominal_review_capacity"],
                    "assumed_prevalence": float(prevalence),
                    "cost_scenario": scenario["name"],
                    **costs,
                }
                row.update(expected_utility_per_1000(tpr, fpr, prevalence, costs))
                rows.append(row)
    return rows
