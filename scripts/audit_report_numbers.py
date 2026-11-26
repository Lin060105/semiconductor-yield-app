"""Audit the numbers in the manuscript, the Chinese report, and the oral guide (read-only).

Each check recomputes one reported value from a result CSV (or a provenance or
configuration file), formats it the way the document prints it, and confirms
that the formatted text appears in the named documents. A second pass lists
decimal numbers in each document that no check covers, so that they can be
reviewed by hand; numbers that are settings rather than results are listed in
ALLOWED with the reason.

Documents: M = docs/manuscript_draft.md, R = docs/project_report_zh.md,
T = docs/project_tutorial.md.

Usage (from the repository root):
    python scripts/audit_report_numbers.py
Exits with status 1 if any check fails or any decimal number is uncovered.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "results" / "research_v3"
TEMPORAL = V3 / "temporal_formal"
NESTED = V3 / "formal"
DOCS = {
    "M": ROOT / "docs" / "manuscript_draft.md",
    "R": ROOT / "docs" / "project_report_zh.md",
    "T": ROOT / "docs" / "project_tutorial.md",
}
TEXT = {key: path.read_text(encoding="utf-8") for key, path in DOCS.items()}
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)%?(?!\w|\.\d)")
# Text that contains digits but no reported values: links, DOIs, arXiv IDs,
# and cross-references to sections and tables.
NOT_VALUES = re.compile(
    r"https?://\S+|doi:\s*\S+|\b10\.\d{4,}/\S+|arXiv:\S+"
    r"|\b(?:Sections?|Tables?)\s+\d+(?:\.\d+)*[a-z]?(?:\s+(?:to|and)\s+\d+(?:\.\d+)*)?"
)
HEADING_NUMBER = re.compile(r"^#{1,6}\s+(\d+(?:\.\d+)+)", re.MULTILINE)
RESULTS = []
COVERED = {key: set() for key in DOCS}

# Decimal numbers that are settings, arithmetic shown in the text, or software
# versions, not results read from a CSV. Each entry: (document, token, reason).
ALLOWED = [
    ("M", "1.0", "logistic C setting (config.yaml, config_temporal.yaml)"),
    ("M", "1,000", "unit in 'per 1,000 wafers'"),
    ("M", "2,000", "bootstrap iterations; asserted from resolved_config.yaml"),
    ("M", "0.1", "logistic C grid value (config.yaml)"),
    ("M", "0.05", "XGBoost learning rate (config.yaml) and the conventional 0.05 level"),
    ("M", "0.08", "XGBoost learning rate (config.yaml)"),
    ("M", "0.2", "1/n with n = 5 outer folds, shown as arithmetic"),
    ("M", "0.7", "break-even enrichment range, checked as enrichment_low"),
    ("M", "1e-16", "order of magnitude from docs/clean_rerun_comparison_zh.md"),
    ("M", "1e-5", "order of magnitude from docs/clean_rerun_comparison_zh.md"),
    ("R", "1.0", "Holm-adjusted p-values reported as 1.0 (checked as nested_holm_one)"),
    ("R", "0.5", "definition: ROC-AUC 0.5 means random ranking"),
    ("R", "4.0", "licence name CC BY 4.0"),
    ("R", "5.6", "reference to manuscript Section 5.6"),
    ("T", "0.5", "talk duration in minutes"),
    ("T", "1.5", "talk duration in minutes"),
    ("T", "5.5", "model name Opus 5.5 in the header"),
    ("T", "1.0", "Holm-adjusted p-values reported as 1.0 (checked as nested_holm_one)"),
]


def tokens(text):
    return {match.group(0).lstrip("+-") for match in NUMBER.finditer(NOT_VALUES.sub(" ", text))}


def value_tokens(doc):
    """Decimal numbers in a document, minus its own section numbers."""
    sections = set(HEADING_NUMBER.findall(TEXT[doc]))
    return {token for token in tokens(TEXT[doc]) if token not in sections}


def check(label, value, fmt, docs, shown=None):
    """Format `value` with `fmt`; the result must equal `shown` (if given) and appear in every doc."""
    text = fmt(value) if callable(fmt) else fmt.format(value)
    expected = text if shown is None else shown
    problems = []
    if text != expected:
        problems.append(f"computed {text}")
    missing = [doc for doc in docs if expected not in TEXT[doc]]
    if missing:
        problems.append(f"not found in {','.join(missing)}")
    RESULTS.append(("FAIL" if problems else "OK", label, expected, "; ".join(problems)))
    for doc in docs:
        COVERED[doc] |= tokens(expected)


def assert_true(label, condition):
    RESULTS.append(("OK" if condition else "FAIL", label, "", "" if condition else "condition is false"))


def counts(frame, true_col="y_true", pred_col="y_pred"):
    y = frame[true_col].to_numpy()
    pred = frame[pred_col].to_numpy()
    return (
        int(((y == 1) & (pred == 1)).sum()),
        int(((y == 0) & (pred == 1)).sum()),
        int(((y == 1) & (pred == 0)).sum()),
    )


def pooled(path, costs):
    predictions = pd.read_csv(path / "temporal_test_predictions.csv")
    tp, fp, fn = counts(predictions)
    n = len(predictions)
    cost = 1000.0 * (costs["escape_cost"] * fn + costs["review_cost"] * (tp + fp) + costs["overkill_cost"] * fp) / n
    no_review = 1000.0 * costs["escape_cost"] * (tp + fn) / n
    return {"tp": tp, "fp": fp, "fn": fn, "n": n, "cost": cost, "no_review": no_review, "diff": cost - no_review}


def tfn(tp, fp, fn, style):
    return f"{tp} / {fp} / {fn}" if style == "M" else f"{tp}／{fp}／{fn}"


def sign1(value):
    return f"{value:+,.1f}"


def check_dataset_and_config(config, costs, nested_config):
    """Dataset description and the configuration values quoted in the text; returns the break-even share."""
    # results/research_v2/dataset_summary.csv is the raw-data description.
    data = pd.read_csv(ROOT / "results" / "research_v2" / "dataset_summary.csv").iloc[0]
    check("rows", int(data["rows"]), "{:,}", "MRT")
    check("features", int(data["features"]), "{}", "MR")
    check("missing values", int(data["missing_values"]), "{:,}", "MR")
    check("passes", int(data["pass_count"]), "{:,}", "MT")
    check("fails", int(data["fail_count"]), "{}", "MRT")
    check("fail rate", float(data["fail_rate"]), "{:.2%}", "MRT")
    check("always-pass accuracy", data["pass_count"] / data["rows"], "{:.0%}", "R")

    # Configuration values quoted in the text.
    check("escape cost", costs["escape_cost"], "{:g}", "MRT", shown="100")
    assert_true("temporal costs are 100/2/5", (costs["escape_cost"], costs["review_cost"], costs["overkill_cost"]) == (100, 2, 5))
    assert_true("review cap is 20%", float(config["selection"]["max_review_rate"]) == 0.2)
    assert_true("block length 25 and 2,000 iterations", (
        int(config["reporting"]["inference"]["block_length"]) == 25
        and int(config["reporting"]["inference"]["n_iterations"]) == 2000
    ))
    nested_costs = nested_config["selection"]["cost"]
    assert_true("nested cost is 100 FN + 5 FP", (nested_costs["false_negative"], nested_costs["false_positive"]) == (100, 5))
    detect_saving = costs["escape_cost"] - costs["review_cost"]
    false_alarm = costs["review_cost"] + costs["overkill_cost"]
    break_even = false_alarm / (detect_saving + false_alarm)
    check("break-even share", break_even, "{:.1%}", "MRT")
    assert_true("98 saved per detection, 7 per false alarm", (detect_saving, false_alarm) == (98, 7))

    return break_even


def check_temporal_windows(break_even):
    """Per-window temporal table (temporal_test_metrics.csv); returns the metrics frame."""
    metrics = pd.read_csv(TEMPORAL / "temporal_test_metrics.csv").sort_values("window_id").reset_index(drop=True)
    for row in metrics.itertuples():
        w = row.window_id
        check(f"w{w} threshold", row.selected_threshold, "{:.6f}", "M")
        check(f"w{w} counts", (int(row.tp), int(row.fp), int(row.fn)), lambda v: tfn(*v, "M"), "M")
        check(f"w{w} counts (zh)", (int(row.tp), int(row.fp), int(row.fn)), lambda v: tfn(*v, "R"), "RT")
        check(f"w{w} rows (fails)", (int(row.test_rows), int(row.test_fails)), lambda v: f"{v[0]} ({v[1]})", "M")
        check(f"w{w} rows (fails) zh", (int(row.test_rows), int(row.test_fails)), lambda v: f"{v[0]}（{v[1]}）", "RT")
        check(f"w{w} recall", row.recall, "{:.3f}", "M")
        check(f"w{w} precision", row.precision, "{:.3f}", "M")
        check(f"w{w} AP", row.average_precision, "{:.3f}", "M")
        check(f"w{w} cost", row.cost_per_1000_wafers, "{:,.1f}", "MRT")
        check(f"w{w} no-review", row.prevalence_baseline_cost_per_1000_wafers, "{:,.1f}", "MRT")
        check(f"w{w} review rate", row.review_rate, "{:.3f}", "M")
        check(f"w{w} test prevalence", row.test_fail_rate, "{:.3f}", "M")
        check(f"w{w} test prevalence %", row.test_fail_rate, "{:.1%}", "MRT" if w == 0 else "RT")
        check(f"w{w} top-20% lift", row.lift_at_top_20_percent, "{:.2f}", "MRT")
        check(f"w{w} ROC-AUC", row.roc_auc, "{:.3f}", "R")
        check(f"w{w} Brier skill", row.brier_skill_score, "{:.3f}", "M")
        check(f"w{w} Brier skill (zh)", row.brier_skill_score, "{:+.3f}" if row.brier_skill_score > 0 else "{:.3f}", "R")
    check("w2 ROC-AUC", metrics.loc[2, "roc_auc"], "{:.3f}", "MRT")
    check("w0 Brier skill", metrics.loc[0, "brier_skill_score"], "{:.3f}", "T")
    check("lowest test prevalence", metrics["test_fail_rate"].min(), "{:.2%}", "M")
    check("highest test prevalence", metrics["test_fail_rate"].max(), "{:.2%}", "M")
    check("lowest test prevalence (1 dp)", metrics["test_fail_rate"].min(), "{:.1%}", "MRT")
    check("highest test prevalence (1 dp)", metrics["test_fail_rate"].max(), "{:.1%}", "MRT")
    check("enrichment needed at 9.0%", break_even / metrics["test_fail_rate"].max(), "{:.1f}", "M", shown="0.7")
    check("enrichment needed at 2.4%", break_even / metrics["test_fail_rate"].min(), "{:.1f}", "M")

    return metrics


def check_temporal_summary(costs, metrics):
    """Window means, pooled counts, scores, drift, selection, capacity, and inference; returns pooled figures."""
    windows = pd.read_csv(TEMPORAL / "window_summary.csv")
    predictions = pd.read_csv(TEMPORAL / "temporal_test_predictions.csv")
    aggregate = pd.read_csv(TEMPORAL / "aggregate_metrics.csv").set_index("metric")["mean"]
    check("mean AP", aggregate["average_precision"], "{:.3f}", "M")
    check("mean recall", aggregate["recall"], "{:.3f}", "M")
    check("mean precision", aggregate["precision"], "{:.3f}", "M")
    check("mean review rate", aggregate["review_rate"], "{:.3f}", "M")
    check("window-mean cost", aggregate["cost_per_1000_wafers"], "{:,.1f}", "M")
    check("window-mean no-review", metrics["prevalence_baseline_cost_per_1000_wafers"].mean(), "{:,.1f}", "M")
    check("window-mean difference", -aggregate["utility_per_1000_wafers"], sign1, "M")
    check("formal mean false alarms per detection", aggregate["false_alarms_per_detected_fail"], "{:.1f}", "M")
    check("mean top-20% recall", aggregate["recall_at_top_20_percent"], "{:.3f}", "M")
    check("mean top-20% lift", aggregate["lift_at_top_20_percent"], "{:.3f}", "M")
    check("mean Brier", aggregate["brier_score"], "{:.4f}", "MRT")
    check("mean baseline Brier", aggregate["prevalence_baseline_brier_score"], "{:.4f}", "MRT")
    check("mean Brier skill", aggregate["brier_skill_score"], "{:.3f}", "M")
    check("mean log loss", aggregate["log_loss"], "{:.4f}", "M")
    check("mean baseline log loss", aggregate["prevalence_baseline_log_loss"], "{:.4f}", "M")

    formal = pooled(TEMPORAL, costs)
    check("pooled counts", (formal["tp"], formal["fp"], formal["fn"]), lambda v: tfn(*v, "M"), "M")
    check("pooled counts (zh)", (formal["tp"], formal["fp"], formal["fn"]), lambda v: tfn(*v, "R"), "RT")
    check("pooled rows", formal["n"], "{}", "MRT")
    check("pooled fails", formal["tp"] + formal["fn"], "{}", "MRT")
    check("pooled cost", formal["cost"], "{:,.1f}", "MRT")
    check("pooled no-review", formal["no_review"], "{:,.1f}", "MRT")
    check("pooled difference", formal["diff"], sign1, "M")
    check("pooled recall", formal["tp"] / (formal["tp"] + formal["fn"]), "{:.3f}", "M")
    check("pooled recall (2 dp)", formal["tp"] / (formal["tp"] + formal["fn"]), "{:.2f}", "R")
    check("pooled precision", formal["tp"] / (formal["tp"] + formal["fp"]), "{:.3f}", "M")
    check("pooled review rate", (formal["tp"] + formal["fp"]) / formal["n"], "{:.3f}", "M")
    check("pooled prevalence", (formal["tp"] + formal["fn"]) / formal["n"], "{:.3f}", "M")
    check("pooled prevalence %", (formal["tp"] + formal["fn"]) / formal["n"], "{:.1%}", "MRT")
    check("false alarms per detection", formal["fp"] / formal["tp"], "{:.0f}", "M")
    check("inspections per detection", (formal["tp"] + formal["fp"]) / formal["tp"], "{:.0f}", "M")

    w0 = predictions[predictions["window_id"] == 0]["fail_score"]
    w1 = predictions[predictions["window_id"] == 1]["fail_score"]
    check("w0 median score", w0.median(), "{:.3f}", "MR")
    check("w0 90th percentile score", w0.quantile(0.9), "{:.3f}", "M")
    check("w1 lowest calibrated score", w1.min(), "{:.3f}", "MR")
    check("w1 highest calibrated score", w1.max(), "{:.3f}", "MR")

    test_rows = windows[windows["segment"] == "test"].sort_values("window_id")
    train_rows = windows[windows["segment"] == "train"].sort_values("window_id")
    validation_rows = windows[windows["segment"] == "validation"].sort_values("window_id")
    check("validation fails", tuple(validation_rows["fails"].astype(int)), lambda v: "、".join(map(str, v)), "RT")
    check("validation fails (en)", tuple(validation_rows["fails"].astype(int)), lambda v: f"{v[0]}, {v[1]}, {v[2]}, and {v[3]}", "M")
    check("first training fail rate", train_rows["fail_rate"].iloc[0], "{:.1%}", "MRT")
    check("last training fail rate", train_rows["fail_rate"].iloc[-1], "{:.1%}", "MR")
    check("training rows w2", int(train_rows["rows"].iloc[2]), "{:,}", "R")
    check("training rows w3", int(train_rows["rows"].iloc[3]), "{:,}", "R")
    assert_true("training rate exceeds test rate in 3 of 4 windows", int(
        (train_rows["fail_rate"].to_numpy() > test_rows["fail_rate"].to_numpy()).sum()) == 3)
    check("test period start", pd.Timestamp(test_rows["start_timestamp"].iloc[0]),
          lambda t: f"{t.day} {t:%B}", "M")
    check("test period end", pd.Timestamp(test_rows["end_timestamp"].iloc[-1]),
          lambda t: f"{t.day} {t:%B} {t.year}", "M")
    check("data start", train_rows["start_timestamp"].iloc[0][:10], "{}", "R")
    check("data end", test_rows["end_timestamp"].iloc[-1][:10], "{}", "R")
    check("min mean PSI", test_rows["mean_population_stability_index"].min(), "{:.3f}", "MRT")
    check("max mean PSI", test_rows["mean_population_stability_index"].max(), "{:.3f}", "MRT")
    check("min mean PSI (2 dp)", test_rows["mean_population_stability_index"].min(), "{:.2f}", "R")
    check("max mean PSI (2 dp)", test_rows["mean_population_stability_index"].max(), "{:.2f}", "R")
    check("min max-PSI", test_rows["max_population_stability_index"].min(), "{:.3f}", "M")
    check("max max-PSI", test_rows["max_population_stability_index"].max(), "{:.3f}", "M")

    selection = pd.read_csv(TEMPORAL / "validation_selection.csv")
    sentinel = selection[(selection["validation_tp"] == 0) & (selection["validation_fp"] == 0)]
    check("candidate-by-window selections", len(selection), "{}", "MRT")
    check("no-positive selections", len(sentinel), "{}", "MRT")
    check("temporal candidates per window", int(selection.groupby("window_id").size().iloc[0]), "{}", "MR")
    logistic = selection[selection["model_name"] == "logistic_regression"].copy()
    logistic["twin"] = logistic["candidate_id"].str.replace("|sigmoid|", "|none|", regex=False)
    twin_cols = ["validation_operational_cost", "validation_fn", "validation_average_precision"]
    twins_equal = all(
        group[twin_cols].nunique().max() == 1 for _, group in logistic.groupby(["window_id", "twin"])
    )
    assert_true("logistic calibrated twins tie on cost, FN, and AP in every window", twins_equal)
    chosen_logistic = selection[selection["selected"] & (selection["model_name"] == "logistic_regression")]
    assert_true("windows 0 and 3 chose the uncalibrated logistic twin", sorted(chosen_logistic["window_id"]) == [0, 3]
                and set(chosen_logistic["calibration"]) == {"none"})
    w1_rf = selection[(selection["window_id"] == 1) & (selection["model_name"] == "random_forest")
                      & (selection["imbalance_strategy"] == "class_weight")].set_index("calibration")
    check("w1 selected RF validation cost", w1_rf.loc["sigmoid", "validation_operational_cost"], "{:.0f}", "MR")
    check("w1 RF uncalibrated twin cost", w1_rf.loc["none", "validation_operational_cost"], "{:.0f}", "MR")

    capacity = pd.read_csv(TEMPORAL / "capacity_utility_curve.csv")
    utility = capacity.groupby("nominal_review_capacity")["utility_per_1000_wafers"].mean()
    check("mean utility at 20%", utility.loc[0.20], "{:.1f}", "M")
    check("mean utility at 5%", utility.loc[0.05], sign1, "M")
    check("mean utility at 10%", utility.loc[0.10], sign1, "M")

    inference = pd.read_csv(TEMPORAL / "statistical_inference.csv").set_index("metric")
    primary = inference.loc["cost_per_1000_wafers"]
    brier = inference.loc["brier_score"]
    logloss = inference.loc["log_loss"]
    check("primary effect", primary["effect_estimate"], "{:+.3f}", "M")
    check("primary effect (1 dp)", primary["effect_estimate"], "{:.1f}", "MRT")
    check("primary CI", (primary["ci_lower"], primary["ci_upper"]), lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]", "M")
    check("primary CI lower", primary["ci_lower"], "{:.1f}", "MRT")
    check("primary CI upper", primary["ci_upper"], "{:.1f}", "MRT")
    check("primary CI lower (about)", -primary["ci_lower"], "{:.0f}", "MRT")
    check("primary CI upper (about)", primary["ci_upper"], "{:.0f}", "MRT")
    check("primary p (4 dp)", primary["raw_p_value"], "{:.4f}", "M")
    check("primary p", primary["raw_p_value"], "{:.3f}", "MRT")
    check("Brier effect", brier["effect_estimate"], "{:+.6f}", "M")
    check("Brier effect (4 dp)", brier["effect_estimate"], "{:+.4f}", "MRT")
    check("Brier CI", (brier["ci_lower"], brier["ci_upper"]), lambda v: f"[{v[0]:.6f}, {v[1]:.6f}]", "M")
    check("Brier CI (4 dp)", (brier["ci_lower"], brier["ci_upper"]), lambda v: f"{v[0]:.4f} to {v[1]:.4f}", "M")
    check("Brier raw p", brier["raw_p_value"], "{:.4f}", "M")
    check("Brier Holm p", brier["adjusted_p_value"], "{:.4f}", "M")
    check("Brier Holm p (3 dp)", brier["adjusted_p_value"], "{:.3f}", "MRT")
    check("log loss effect", logloss["effect_estimate"], "{:+.6f}", "M")
    check("log loss CI", (logloss["ci_lower"], logloss["ci_upper"]), lambda v: f"[{v[0]:.6f}, {v[1]:.6f}]", "M")
    check("log loss p", logloss["raw_p_value"], "{:.4f}", "M")

    return formal


def check_nested():
    """Nested-CV secondary tables and inference."""
    nested_aggregate = pd.read_csv(NESTED / "aggregate_metrics.csv").pivot(
        index="metric", columns="evaluation_role", values="mean")
    nested_rows = [
        ("cost_per_sample", "{:.3f}", "MRT"), ("recall", "{:.3f}", "MR"), ("precision", "{:.3f}", "M"),
        ("average_precision", "{:.3f}", "MR"), ("pr_auc", "{:.3f}", "M"), ("roc_auc", "{:.3f}", "MR"),
        ("brier_score", "{:.4f}", "M"), ("brier_skill_score", "{:.3f}", "M"), ("log_loss", "{:.3f}", "M"),
        ("recall_at_top_20_percent", "{:.3f}", "MR"),
    ]
    for metric, fmt, docs in nested_rows:
        check(f"nested selected {metric}", nested_aggregate.loc[metric, "selected_procedure"], fmt, docs)
        check(f"nested baseline {metric}", nested_aggregate.loc[metric, "primary_baseline"], fmt, docs)
    check("nested selected recall (guide)", nested_aggregate.loc["recall", "selected_procedure"], "{:.3f}", "T")
    brier_diff = nested_aggregate.loc["brier_score", "selected_procedure"] - nested_aggregate.loc["brier_score", "primary_baseline"]
    check("nested Brier difference", brier_diff, "{:+.4f}", "M")
    check("nested recall (2 dp)", nested_aggregate.loc["recall", "selected_procedure"], "{:.2f}", "RT")

    nested_inference = pd.read_csv(NESTED / "statistical_inference.csv").set_index("metric")
    for metric, docs in [("cost_per_sample", "MRT"), ("average_precision", "MR"), ("recall", "MR"),
                         ("brier_skill_score", "M"), ("log_loss", "M"), ("precision", "M"), ("pr_auc", "M"),
                         ("roc_auc", "MR"), ("recall_at_top_20_percent", "MR")]:
        row = nested_inference.loc[metric]
        check(f"nested effect {metric}", row["effect_estimate"], "{:+.3f}", docs)
        if not np.isnan(row["ci_lower"]):
            check(f"nested CI {metric}", (row["ci_lower"], row["ci_upper"]), lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]", "M")
            check(f"nested raw p {metric}", row["raw_p_value"], "{:.4f}", "M")
    cost_row = nested_inference.loc["cost_per_sample"]
    check("nested cost CI lower", cost_row["ci_lower"], "{:.3f}", "MRT")
    check("nested cost CI upper", cost_row["ci_upper"], "{:.3f}", "MRT")
    check("nested cost p", cost_row["raw_p_value"], "{:.3f}", "MRT")
    secondary = nested_inference.loc[["average_precision", "recall", "brier_skill_score", "log_loss"], "adjusted_p_value"]
    assert_true("all nested Holm-adjusted secondary p-values are 1.0", bool((secondary == 1.0).all()))
    check("nested Holm p", 1.0, "{:.4f}", "M")
    check("nested_holm_one", 1.0, "{:.1f}", "RT")

    outer = pd.read_csv(NESTED / "outer_test_metrics.csv")
    outer["flagged"] = (outer["tp"] + outer["fp"]) / outer["outer_test_rows"]
    for role, label in [("selected_procedure", "selected"), ("primary_baseline", "baseline")]:
        part = outer[outer["evaluation_role"] == role].sort_values("outer_fold")
        for fold, value in zip(part["outer_fold"], part["flagged"]):
            check(f"nested {label} flagged fold {fold}", value, "{:.1%}", "M")
        check(f"nested {label} mean flagged", part["flagged"].mean(), "{:.1%}", "MRT")
    selected_outer = outer[outer["evaluation_role"] == "selected_procedure"]
    check("nested mean flagged (abstract)", selected_outer["flagged"].mean(), "{:.0%}", "M")
    ratio = (outer["outer_test_rows"] / outer["outer_train_rows"]).mean()
    check("variance-correction ratio", ratio, "{:.2f}", "M")
    check("variance correction", 1 / 5 + ratio, "{:.2f}", "M")
    selections = pd.read_csv(NESTED / "outer_fold_selections.csv")
    selections = selections[selections["evaluation_role"] == "selected_procedure"]
    model_counts = selections["model_name"].value_counts()
    assert_true("nested picks: 3 random forest, 2 XGBoost, 5 distinct candidates", (
        int(model_counts.get("random_forest", 0)) == 3 and int(model_counts.get("xgboost", 0)) == 2
        and selections["candidate_id"].nunique() == 5
    ))
    trace = pd.read_csv(NESTED / "inner_selection_trace.csv")
    check("nested candidates", trace["candidate_id"].nunique(), "{}", "MR")


def check_provenance():
    """Configuration hashes, commits, and Python version quoted in Section 8."""
    for name, path in [("temporal", TEMPORAL), ("nested", NESTED)]:
        provenance = json.loads((path / "run_provenance.json").read_text(encoding="utf-8"))
        check(f"{name} config hash", provenance["config"]["sha256"], "{}", "M")
        check(f"{name} git SHA", provenance["git"]["sha"], "{}", "M")
        check(f"{name} Python", provenance["python"]["version"], "{}", "M")
    for name, folder, short in [("temporal clean", "temporal_formal_clean", "97881b8"), ("nested clean", "formal_clean", "ba66933")]:
        provenance = json.loads((V3 / folder / "run_provenance.json").read_text(encoding="utf-8"))
        check(f"{name} git SHA", provenance["git"]["sha"][:7], "{}", "M", shown=short)
        assert_true(f"{name} recorded a clean worktree", provenance["git"]["dirty"] is False)


def check_fixed_candidates(costs, metrics, formal):
    """Post hoc E1."""
    fixed = {}
    for key, folder in [("logistic", "exploratory_fixed_logistic"), ("rf", "exploratory_fixed_rf")]:
        path = V3 / folder
        result = pooled(path, costs)
        fixed_inference = pd.read_csv(path / "statistical_inference.csv").set_index("metric").loc["cost_per_1000_wafers"]
        fixed_metrics = pd.read_csv(path / "temporal_test_metrics.csv").sort_values("window_id")
        fixed_selection = pd.read_csv(path / "validation_selection.csv").sort_values("window_id")
        fixed[key] = (result, fixed_metrics, fixed_selection)
        check(f"E1 {key} counts", (result["tp"], result["fp"], result["fn"]), lambda v: tfn(*v, "M"), "M")
        check(f"E1 {key} counts (zh)", (result["tp"], result["fp"], result["fn"]), lambda v: tfn(*v, "R"), "R")
        check(f"E1 {key} cost", result["cost"], "{:,.1f}", "MR")
        check(f"E1 {key} difference", result["diff"], sign1, "MRT" if key == "logistic" else "MR")
        check(f"E1 {key} interval", (fixed_inference["ci_lower"], fixed_inference["ci_upper"]),
              lambda v: f"[{v[0]:.1f}, {v[1]:.1f}]", "M")
        check(f"E1 {key} interval (zh)", (fixed_inference["ci_lower"], fixed_inference["ci_upper"]),
              lambda v: f"{v[0]:.1f} 到 {v[1]:.1f}", "R")
        assert_true(f"E1 {key} effect equals pooled difference", abs(fixed_inference["effect_estimate"] - result["diff"]) < 1e-9)
        check(f"E1 {key} window costs", tuple(fixed_metrics["cost_per_1000_wafers"]),
              lambda v: " / ".join(f"{x:,.1f}" for x in v), "M")
        sentinel_windows = fixed_selection[(fixed_selection["validation_tp"] == 0) & (fixed_selection["validation_fp"] == 0)]
        assert_true(f"E1 {key}: validation chose no review in 2 of 4 windows", len(sentinel_windows) == 2)
    check("formal window costs", tuple(metrics["cost_per_1000_wafers"]), lambda v: " / ".join(f"{x:,.1f}" for x in v), "M")
    logistic_result, logistic_metrics, logistic_selection = fixed["logistic"]
    check("E1 fewer false alarms", formal["fp"] - logistic_result["fp"], "{}", "MRT")
    fp_by_window = metrics.set_index("window_id")["fp"] - logistic_metrics.set_index("window_id")["fp"]
    check("E1 fewer false alarms in window 2", int(fp_by_window.loc[2]), "{}", "MR")
    check("E1 more false alarms in window 1", int(-fp_by_window.loc[1]), "{}", "MR")
    assert_true("E1 logistic detects the same two fails", logistic_result["tp"] == formal["tp"] == 2)
    flagged = []
    for key in fixed:
        _, fixed_metrics, fixed_selection = fixed[key]
        no_review = fixed_selection[(fixed_selection["validation_tp"] == 0) & (fixed_selection["validation_fp"] == 0)]["window_id"]
        part = fixed_metrics[fixed_metrics["window_id"].isin(no_review)]
        flagged += list((part["tp"] + part["fp"]).astype(int))
    assert_true("E1 frozen no-review thresholds flagged one to seven test wafers", min(flagged) == 1 and max(flagged) == 7)


def check_calibration():
    """Post hoc E2."""
    ranges = {}
    for model, folder_e1 in [("logistic", "exploratory_fixed_logistic"), ("rf", "exploratory_fixed_rf")]:
        runs = {"none": V3 / folder_e1}
        for method in ["sigmoid", "platt_unpenalized"]:
            runs[method] = V3 / f"exploratory_calibration_{model}_{method}"
        decisions = []
        for method, path in runs.items():
            run_predictions = pd.read_csv(path / "temporal_test_predictions.csv")
            score_range = run_predictions.groupby("window_id")["fail_score"].agg(lambda s: s.max() - s.min())
            ranges[(model, method)] = score_range.median()
            check(f"E2 {model} {method} median range", score_range.median(), "{:.4f}", "MR")
            run_metrics = pd.read_csv(path / "temporal_test_metrics.csv").sort_values("window_id")
            check(f"E2 {model} {method} Brier skill", tuple(run_metrics["brier_skill_score"]),
                  lambda v: " / ".join(f"{x:.3f}" for x in v), "M")
            decisions.append(tuple(map(tuple, run_metrics[["tp", "fp", "fn"]].astype(int).to_numpy())))
        assert_true(f"E2 {model}: identical TP/FP/FN under all three calibrations", len(set(decisions)) == 1)
        check(f"E2 {model} range ratio", ranges[(model, "platt_unpenalized")] / ranges[(model, "sigmoid")], "{:.2f}", "MR" if model == "logistic" else "MRT")


def check_shuffled_order(costs, formal):
    """Post hoc E3."""
    e3 = []
    for seed in range(1, 21):
        path = V3 / "exploratory_shuffled_order" / f"seed_{seed:02d}"
        result = pooled(path, costs)
        seed_windows = pd.read_csv(path / "window_summary.csv")
        result["prevalence"] = (result["tp"] + result["fn"]) / result["n"]
        result["enrichment"] = (result["tp"] / (result["tp"] + result["fp"])) / result["prevalence"]
        result["psi"] = seed_windows[seed_windows["segment"] == "test"]["mean_population_stability_index"].tolist()
        result["train_rate"] = seed_windows[seed_windows["segment"] == "train"]["fail_rate"].tolist()
        e3.append(result)
    diffs = np.array([r["diff"] for r in e3])
    assert_true("E3 all 20 shuffles cheaper than no review", int((diffs < 0).sum()) == 20)
    assert_true("E3 chronological +146.0 above all 20 shuffles", bool((formal["diff"] > diffs).all()))
    check("E3 min difference", diffs.min(), "{:,.1f}", "MR")
    check("E3 max difference", diffs.max(), "{:,.1f}", "MR")
    check("E3 median difference", np.median(diffs), "{:,.1f}", "MRT")
    check("E3 lower quartile", np.percentile(diffs, 25), "{:,.1f}", "M")
    check("E3 upper quartile", np.percentile(diffs, 75), "{:,.1f}", "M")
    psi = [value for r in e3 for value in r["psi"]]
    check("E3 min test PSI", min(psi), "{:.3f}", "MR")
    check("E3 max test PSI", max(psi), "{:.3f}", "MR")
    prevalence = [r["prevalence"] for r in e3]
    check("E3 min prevalence", min(prevalence), "{:.1%}", "MRT")
    check("E3 max prevalence", max(prevalence), "{:.1%}", "MRT")
    no_review = [r["no_review"] for r in e3]
    check("E3 min no-review", min(no_review), "{:,.1f}", "M")
    check("E3 max no-review", max(no_review), "{:,.1f}", "M")
    train_rate = [value for r in e3 for value in r["train_rate"]]
    check("E3 min training rate", min(train_rate), "{:.1%}", "MR")
    check("E3 max training rate", max(train_rate), "{:.1%}", "MR")
    enrichment = [r["enrichment"] for r in e3]
    check("E3 min enrichment", min(enrichment), "{:.2f}", "MR")
    check("E3 max enrichment", max(enrichment), "{:.2f}", "MR")
    check("E3 median enrichment", float(np.median(enrichment)), "{:.2f}", "MR")
    formal_enrichment = (formal["tp"] / (formal["tp"] + formal["fp"])) / ((formal["tp"] + formal["fn"]) / formal["n"])
    check("chronological enrichment", formal_enrichment, "{:.2f}", "MR")


def check_block_length():
    """Post hoc E4."""
    e4 = pd.read_csv(V3 / "exploratory_block_length" / "block_length_sensitivity.csv")
    for row in e4.itertuples():
        if row.metric == "cost_per_1000_wafers":
            check(f"E4 L={row.block_length} cost CI", (row.ci_lower, row.ci_upper), lambda v: f"[{v[0]:.1f}, {v[1]:.1f}]", "M")
            check(f"E4 L={row.block_length} cost CI (zh)", (row.ci_lower, row.ci_upper), lambda v: f"{v[0]:.1f} 到 {v[1]:.1f}", "R")
            check(f"E4 L={row.block_length} cost p", row.raw_p_value, "{:.4f}", "M")
        else:
            check(f"E4 L={row.block_length} {row.metric} CI", (row.ci_lower, row.ci_upper), lambda v: f"[{v[0]:.4f}, {v[1]:.4f}]", "M")
            check(f"E4 L={row.block_length} {row.metric} CI (zh)", (row.ci_lower, row.ci_upper), lambda v: f"{v[0]:.4f} 到 {v[1]:.4f}", "R")
            check(f"E4 L={row.block_length} {row.metric} Holm p", row.adjusted_p_value, "{:.4f}", "M")
    e4_25 = e4[(e4["block_length"] == 25) & (e4["metric"] == "log_loss")].iloc[0]
    check("E4 log loss upper at 25", e4_25["ci_upper"], "{:.6f}", "M")
    assert_true("E4 effects do not depend on block length", bool((e4.groupby("metric")["effect_estimate"].nunique() == 1).all()))
    cost_rows = e4[e4["metric"] == "cost_per_1000_wafers"]
    assert_true("E4 primary CI includes zero at every block length", bool(((cost_rows["ci_lower"] < 0) & (cost_rows["ci_upper"] > 0)).all()))


def report():
    """Print failures and uncovered decimals; return the exit status."""
    failures = [r for r in RESULTS if r[0] == "FAIL"]
    for status, label, shown, problem in RESULTS:
        if status == "FAIL":
            print(f"FAIL  {label}: {shown} {problem}")
    allowed = {(doc, token) for doc, token, _ in ALLOWED}
    uncovered = {}
    for doc, text in TEXT.items():
        missing = sorted(token for token in value_tokens(doc) if token not in COVERED[doc] and (doc, token) not in allowed)
        if missing:
            uncovered[doc] = missing
    for doc, missing in uncovered.items():
        print(f"UNCOVERED in {DOCS[doc].name}: {', '.join(missing)}")
    print(f"{len(RESULTS) - len(failures)} of {len(RESULTS)} checks passed; "
          f"{sum(len(v) for v in uncovered.values())} uncovered decimal numbers.")
    return 1 if failures or uncovered else 0


def main():
    config = yaml.safe_load((TEMPORAL / "resolved_config.yaml").read_text(encoding="utf-8"))
    costs = config["selection"]["utility"]
    nested_config = yaml.safe_load((NESTED / "resolved_config.yaml").read_text(encoding="utf-8"))
    break_even = check_dataset_and_config(config, costs, nested_config)
    metrics = check_temporal_windows(break_even)
    formal = check_temporal_summary(costs, metrics)
    check_nested()
    check_provenance()
    check_fixed_candidates(costs, metrics, formal)
    check_calibration()
    check_shuffled_order(costs, formal)
    check_block_length()
    return report()


if __name__ == "__main__":
    sys.exit(main())
