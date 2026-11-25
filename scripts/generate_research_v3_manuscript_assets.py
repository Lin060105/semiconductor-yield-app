"""Generate manuscript-only figures and a verified v3 result digest.

The script validates both formal output directories before reading them and
writes only below ``docs/``.  It never modifies the manifest-covered formal
result directories.
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.output_validation import validate_output_directory  # noqa: E402


FORMAL_DIR = REPO_ROOT / "results" / "research_v3" / "formal"
TEMPORAL_DIR = REPO_ROOT / "results" / "research_v3" / "temporal_formal"
FIGURE_DIR = REPO_ROOT / "docs" / "figures"
SUMMARY_PATH = REPO_ROOT / "docs" / "research_v3_verified_results_summary.md"


def _save_figure(figure, filename):
    path = FIGURE_DIR / filename
    figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def _temporal_precision_recall(predictions, test_metrics):
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    colors = plt.cm.viridis(np.linspace(0.08, 0.9, predictions.window_id.nunique()))
    for color, (window_id, group) in zip(
        colors,
        predictions.groupby("window_id", sort=True),
    ):
        precision, recall, _ = precision_recall_curve(
            group["y_true"],
            group["fail_score"],
        )
        ap = average_precision_score(group["y_true"], group["fail_score"])
        fail_rate = group["y_true"].mean()
        axis.plot(
            recall,
            precision,
            color=color,
            linewidth=1.8,
            label=f"Window {window_id}: AP={ap:.3f}, prevalence={fail_rate:.3f}",
        )

    pooled_prevalence = predictions["y_true"].mean()
    mean_ap = test_metrics["average_precision"].mean()
    axis.axhline(
        pooled_prevalence,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label=f"Pooled prevalence={pooled_prevalence:.3f}",
    )
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
        title=f"Temporal test precision-recall curves (mean window AP={mean_ap:.3f})",
    )
    axis.grid(alpha=0.22)
    axis.legend(loc="upper right", fontsize=8)
    figure.tight_layout()
    return _save_figure(figure, "research_v3_temporal_pr_curves.png")


def _gain_at_rates(group, rates):
    ordered = group.sort_values("fail_score", ascending=False)
    positives = ordered["y_true"].to_numpy(dtype=float)
    total_positives = positives.sum()
    cumulative = positives.cumsum()
    gains = []
    for rate in rates:
        reviewed = min(len(ordered), max(1, int(np.ceil(rate * len(ordered)))))
        gains.append(cumulative[reviewed - 1] / total_positives)
    return np.asarray(gains)


def _nested_gain_lift(predictions):
    rates = np.linspace(0.01, 1.0, 100)
    labels = {
        "selected_procedure": "Nested-CV selected procedure",
        "primary_baseline": "Pre-specified logistic baseline",
    }
    colors = {
        "selected_procedure": "#0072B2",
        "primary_baseline": "#D55E00",
    }
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))

    for role in ("selected_procedure", "primary_baseline"):
        role_rows = predictions.loc[predictions["evaluation_role"] == role]
        fold_gains = np.vstack(
            [
                _gain_at_rates(group, rates)
                for _, group in role_rows.groupby("outer_fold", sort=True)
            ]
        )
        mean_gain = fold_gains.mean(axis=0)
        lower = fold_gains.min(axis=0)
        upper = fold_gains.max(axis=0)
        mean_lift = mean_gain / rates
        axes[0].plot(rates, mean_gain, color=colors[role], label=labels[role])
        axes[0].fill_between(rates, lower, upper, color=colors[role], alpha=0.12)
        axes[1].plot(rates, mean_lift, color=colors[role], label=labels[role])

    axes[0].plot(rates, rates, color="black", linestyle="--", label="Random ranking")
    axes[1].axhline(1.0, color="black", linestyle="--", label="Random ranking")
    axes[0].set(
        xlabel="Fraction of wafers reviewed",
        ylabel="Fraction of fails captured",
        title="Mean cumulative gain across outer folds",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axes[1].set(
        xlabel="Fraction of wafers reviewed",
        ylabel="Lift over random ranking",
        title="Mean lift across outer folds",
        xlim=(0, 1),
        ylim=(0, None),
    )
    for axis in axes:
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    figure.tight_layout()
    return _save_figure(figure, "research_v3_nested_gain_lift.png")


def _temporal_capacity_utility(capacity):
    grouped = capacity.groupby("nominal_review_capacity")["utility_per_1000_wafers"]
    summary = grouped.agg(["mean", "min", "max"]).reset_index()
    x = summary["nominal_review_capacity"].to_numpy(dtype=float) * 100
    mean = summary["mean"].to_numpy(dtype=float)
    lower = summary["min"].to_numpy(dtype=float)
    upper = summary["max"].to_numpy(dtype=float)

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(x, mean, marker="o", linewidth=2, color="#0072B2", label="Mean")
    axis.fill_between(x, lower, upper, color="#0072B2", alpha=0.16, label="Window range")
    axis.axhline(0, color="black", linestyle="--", linewidth=1.1)
    axis.axvline(20, color="#D55E00", linestyle=":", linewidth=1.4, label="20% selection cap")
    axis.set(
        xlabel="Nominal review capacity (%)",
        ylabel="Utility vs no review per 1,000 wafers",
        title="Temporal review-capacity utility under the pre-specified costs",
    )
    axis.grid(alpha=0.22)
    axis.legend(fontsize=8)
    figure.tight_layout()
    return _save_figure(figure, "research_v3_temporal_capacity_utility.png")


def _temporal_calibration(predictions):
    rows = predictions.copy()
    rows["bin"] = pd.qcut(rows["fail_score"], q=10, duplicates="drop")
    calibration = rows.groupby("bin", observed=True).agg(
        mean_score=("fail_score", "mean"),
        observed_rate=("y_true", "mean"),
        rows=("y_true", "size"),
    )

    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    axis.plot([0, 1], [0, 1], color="black", linestyle="--", label="Perfect calibration")
    axis.plot(
        calibration["mean_score"],
        calibration["observed_rate"],
        marker="o",
        linewidth=1.8,
        color="#CC79A7",
        label="Pooled temporal quantile bins",
    )
    axis.axhline(
        rows["y_true"].mean(),
        color="#009E73",
        linestyle=":",
        label=f"Pooled prevalence={rows['y_true'].mean():.3f}",
    )
    for _, row in calibration.iterrows():
        axis.annotate(
            str(int(row["rows"])),
            (row["mean_score"], row["observed_rate"]),
            xytext=(3, 4),
            textcoords="offset points",
            fontsize=7,
        )
    upper = max(0.25, calibration[["mean_score", "observed_rate"]].to_numpy().max() * 1.12)
    axis.set(
        xlabel="Mean predicted fail score",
        ylabel="Observed fail rate",
        xlim=(0, upper),
        ylim=(0, upper),
        title="Temporal calibration (labels show rows per bin)",
    )
    axis.grid(alpha=0.22)
    axis.legend(fontsize=8)
    figure.tight_layout()
    return _save_figure(figure, "research_v3_temporal_calibration.png")


def _temporal_drift(window_summary):
    test = window_summary.loc[window_summary["segment"] == "test"].sort_values("window_id")
    x = test["window_id"].to_numpy(dtype=int)

    figure, left = plt.subplots(figsize=(7.2, 4.8))
    right = left.twinx()
    left.bar(
        x,
        test["fail_rate"] * 100,
        color="#56B4E9",
        alpha=0.68,
        label="Test fail rate",
    )
    right.plot(
        x,
        test["mean_population_stability_index"],
        color="#009E73",
        marker="o",
        label="Mean feature PSI",
    )
    right.plot(
        x,
        test["max_population_stability_index"],
        color="#D55E00",
        marker="s",
        label="Maximum feature PSI",
    )
    left.set(
        xlabel="Temporal window",
        ylabel="Fail prevalence (%)",
        title="Temporal prevalence and feature-distribution drift",
        xticks=x,
    )
    right.set_ylabel("Population stability index (PSI)")
    left.grid(axis="y", alpha=0.22)
    handles_left, labels_left = left.get_legend_handles_labels()
    handles_right, labels_right = right.get_legend_handles_labels()
    left.legend(handles_left + handles_right, labels_left + labels_right, fontsize=8)
    figure.tight_layout()
    return _save_figure(figure, "research_v3_temporal_drift.png")


def _metric_mean(frame, metric, role=None):
    rows = frame.loc[frame["metric"] == metric]
    if role is not None:
        rows = rows.loc[rows["evaluation_role"] == role]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one row for metric={metric}, role={role}")
    return float(rows.iloc[0]["mean"])


def _format_interval(row):
    return f"[{row['ci_lower']:.6f}, {row['ci_upper']:.6f}]"


def _write_summary(formal_validation, temporal_validation, paths):
    temporal_agg = pd.read_csv(TEMPORAL_DIR / "aggregate_metrics.csv")
    temporal_metrics = pd.read_csv(TEMPORAL_DIR / "temporal_test_metrics.csv")
    temporal_inference = pd.read_csv(TEMPORAL_DIR / "statistical_inference.csv")
    temporal_windows = pd.read_csv(TEMPORAL_DIR / "window_summary.csv")
    formal_agg = pd.read_csv(FORMAL_DIR / "aggregate_metrics.csv")
    formal_inference = pd.read_csv(FORMAL_DIR / "statistical_inference.csv")
    selections = pd.read_csv(FORMAL_DIR / "outer_fold_selections.csv")

    lines = [
        "# Research v3 Verified Results Summary",
        "",
        "This file is generated from manifest-validated formal CSV outputs. It is a manuscript aid, not a new formal result directory.",
        "",
        "## Provenance gates",
        "",
        "| Protocol | Manifest files | Resolved-config SHA-256 | Git SHA | Dirty at run time |",
        "| --- | ---: | --- | --- | --- |",
        (
            f"| Temporal primary | {temporal_validation['file_count']} | "
            f"`{temporal_validation['config_sha256']}` | `{temporal_validation['git_sha']}` | "
            f"{temporal_validation['git_dirty']} |"
        ),
        (
            f"| Random nested-CV secondary | {formal_validation['file_count']} | "
            f"`{formal_validation['config_sha256']}` | `{formal_validation['git_sha']}` | "
            f"{formal_validation['git_dirty']} |"
        ),
        "",
        "## Temporal primary results",
        "",
        "| Window | Test rows | Fails | Fail rate | Selected model | Strategy | Calibration | Threshold | Recall | Precision | AP | Cost/1,000 | Review rate |",
        "| ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in temporal_metrics.sort_values("window_id").iterrows():
        lines.append(
            f"| {int(row['window_id'])} | {int(row['test_rows'])} | {int(row['test_fails'])} | "
            f"{row['test_fail_rate']:.4f} | {row['model_name']} | {row['imbalance_strategy']} | "
            f"{row['calibration']} | {row['selected_threshold']:.6f} | {row['recall']:.4f} | "
            f"{row['precision']:.4f} | {row['average_precision']:.4f} | "
            f"{row['cost_per_1000_wafers']:.2f} | {row['review_rate']:.4f} |"
        )

    pooled_tp = int(temporal_metrics["tp"].sum())
    pooled_fp = int(temporal_metrics["fp"].sum())
    pooled_fn = int(temporal_metrics["fn"].sum())
    pooled_reviewed = int(temporal_metrics["reviewed_rows"].sum())
    pooled_rows = int(temporal_metrics["test_rows"].sum())
    lines.extend(
        [
            "",
            "### Pooled non-overlapping temporal action counts",
            "",
            f"- TP={pooled_tp}, FP={pooled_fp}, FN={pooled_fn}, reviewed={pooled_reviewed}, rows={pooled_rows}.",
            f"- Pooled recall={pooled_tp / (pooled_tp + pooled_fn):.6f}; precision={pooled_tp / (pooled_tp + pooled_fp):.6f}; review rate={pooled_reviewed / pooled_rows:.6f}.",
            f"- Pooled false alarms per detected fail={pooled_fp / pooled_tp:.6f}; number needed to inspect={pooled_reviewed / pooled_tp:.6f}.",
            "- The across-window means for the last two ratios use only windows with at least one detected fail; the pooled ratios retain the zero-detection windows.",
        ]
    )

    temporal_metric_names = [
        "recall",
        "precision",
        "average_precision",
        "pr_auc",
        "roc_auc",
        "cost_per_1000_wafers",
        "utility_per_1000_wafers",
        "review_rate",
        "false_alarms_per_detected_fail",
        "number_needed_to_inspect",
        "recall_at_top_20_percent",
        "lift_at_top_20_percent",
        "brier_score",
        "prevalence_baseline_brier_score",
        "brier_skill_score",
        "log_loss",
        "prevalence_baseline_log_loss",
    ]
    lines.extend(["", "### Mean across four temporal windows", "", "| Metric | Mean |", "| --- | ---: |"])
    for metric in temporal_metric_names:
        lines.append(f"| {metric} | {_metric_mean(temporal_agg, metric):.6f} |")

    lines.extend(
        [
            "",
            "### Temporal inference",
            "",
            "Effects are selected procedure minus the stated baseline. Secondary p-values are Holm-adjusted.",
            "",
            "| Metric | Role | Effect | 95% CI | Raw p | Adjusted p | Favors selected |",
            "| --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for _, row in temporal_inference.iterrows():
        lines.append(
            f"| {row['metric']} | {row['endpoint_role']} | {row['effect_estimate']:.6f} | "
            f"{_format_interval(row)} | {row['raw_p_value']:.6f} | {row['adjusted_p_value']:.6f} | "
            f"{row['effect_favors_selected']} |"
        )

    lines.extend(
        [
            "",
            "## Random nested-CV secondary results",
            "",
            "| Metric | Selected procedure | Pre-specified baseline | Difference |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    nested_metric_names = [
        "recall",
        "precision",
        "average_precision",
        "pr_auc",
        "roc_auc",
        "cost_per_sample",
        "brier_score",
        "brier_skill_score",
        "log_loss",
        "recall_at_top_20_percent",
    ]
    for metric in nested_metric_names:
        selected = _metric_mean(formal_agg, metric, "selected_procedure")
        baseline = _metric_mean(formal_agg, metric, "primary_baseline")
        lines.append(f"| {metric} | {selected:.6f} | {baseline:.6f} | {selected - baseline:+.6f} |")

    lines.extend(
        [
            "",
            "### Outer-fold selections",
            "",
            "| Fold | Model | Strategy | Features | Calibration | Threshold | Hyperparameters |",
            "| ---: | --- | --- | --- | --- | ---: | --- |",
        ]
    )
    selected_rows = selections.loc[selections["evaluation_role"] == "selected_procedure"]
    for _, row in selected_rows.sort_values("outer_fold").iterrows():
        lines.append(
            f"| {int(row['outer_fold'])} | {row['model_name']} | {row['imbalance_strategy']} | "
            f"{row['feature_selection_k']} | {row['calibration']} | {row['selected_threshold']:.6f} | "
            f"`{row['hyperparameters']}` |"
        )

    lines.extend(
        [
            "",
            "### Nested-CV inference",
            "",
            "| Metric | Role | Effect | 95% CI | Raw p | Adjusted p | Favors selected |",
            "| --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    tested = formal_inference.loc[formal_inference["raw_p_value"].notna()]
    for _, row in tested.iterrows():
        lines.append(
            f"| {row['metric']} | {row['endpoint_role']} | {row['effect_estimate']:.6f} | "
            f"{_format_interval(row)} | {row['raw_p_value']:.6f} | {row['adjusted_p_value']:.6f} | "
            f"{row['effect_favors_selected']} |"
        )

    test_windows = temporal_windows.loc[temporal_windows["segment"] == "test"]
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- The temporal protocol is primary and its confirmatory cost comparison is not statistically supported.",
            "- Mean temporal recall is 0.125; three of four windows detect no failed sample at the selected threshold.",
            "- Temporal Brier score is worse than the prevalence baseline on average; probability scores must not be presented as deployment-ready risk estimates.",
            "- Nested-CV directions for cost, AP, and top-20% recall are favorable, but the corrected primary interval crosses zero and all Holm-adjusted secondary p-values equal 1.0.",
            "- Five different candidates are selected in five outer folds, so configuration selection is unstable.",
            f"- Temporal test fail rates range from {test_windows['fail_rate'].min():.4f} to {test_windows['fail_rate'].max():.4f}.",
            "- The cost values are scenario-based research units, not fab-approved currency or economics.",
            "",
            "## Generated figures",
            "",
        ]
    )
    for path in paths:
        lines.append(f"- `{path.relative_to(REPO_ROOT).as_posix()}`")

    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    formal_validation = validate_output_directory(
        FORMAL_DIR,
        expected_protocol="random_stratified_nested_cv_secondary",
    )
    temporal_validation = validate_output_directory(
        TEMPORAL_DIR,
        expected_protocol="temporal_primary",
    )
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    temporal_predictions = pd.read_csv(TEMPORAL_DIR / "temporal_test_predictions.csv")
    temporal_metrics = pd.read_csv(TEMPORAL_DIR / "temporal_test_metrics.csv")
    nested_predictions = pd.read_csv(FORMAL_DIR / "outer_test_predictions.csv")
    capacity = pd.read_csv(TEMPORAL_DIR / "capacity_utility_curve.csv")
    window_summary = pd.read_csv(TEMPORAL_DIR / "window_summary.csv")

    paths = [
        _temporal_precision_recall(temporal_predictions, temporal_metrics),
        _nested_gain_lift(nested_predictions),
        _temporal_capacity_utility(capacity),
        _temporal_calibration(temporal_predictions),
        _temporal_drift(window_summary),
    ]
    _write_summary(formal_validation, temporal_validation, paths)
    print(f"Wrote {len(paths)} figures and {SUMMARY_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
