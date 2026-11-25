import argparse
import copy
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from experiments.data_pipeline import LeakageSafePreprocessor, load_dataset_from_config
from experiments.metrics import calibration_metrics, threshold_candidates
from experiments.modeling import predict_fail_scores
from experiments.nested_protocol import build_candidates, fit_candidate
from experiments.operational_metrics import (
    capacity_utility_rows,
    joint_sensitivity_rows,
    score_operational_threshold,
    select_operational_threshold,
    top_fraction_metrics,
)
from experiments.reproducibility import start_run
from experiments.temporal_drift import feature_drift_rows, summarize_feature_drift
from experiments.statistical_inference import (
    apply_endpoint_multiplicity,
    endpoint_lookup,
    endpoint_specs,
    moving_block_paired_inference,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config_temporal.yaml"
REQUIRED_OUTPUTS = [
    "window_summary.csv",
    "feature_drift.csv",
    "validation_selection.csv",
    "temporal_test_predictions.csv",
    "temporal_test_metrics.csv",
    "capacity_utility_curve.csv",
    "cost_threshold_sensitivity.csv",
    "sensitivity_analysis.csv",
    "aggregate_metrics.csv",
    "statistical_inference.csv",
]


@dataclass(frozen=True)
class TemporalWindow:
    window_id: int
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray


@dataclass
class TemporalFittedCandidate:
    preprocessor: LeakageSafePreprocessor
    model: object
    calibrator: object
    fit_metadata: dict

    def predict_scores(self, X):
        transformed = self.preprocessor.transform(X)
        scores = predict_fail_scores(self.model, transformed)
        if self.calibrator is not None:
            scores = self.calibrator.transform(scores)
        return np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)


def load_config(config_path=CONFIG_PATH):
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _timestamp_group_end(timestamps, target_end):
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    if target_end >= len(timestamps):
        return len(timestamps)
    if target_end <= 0:
        return 0
    boundary_timestamp = timestamps.iloc[target_end - 1]
    return int(
        np.searchsorted(
            timestamps.to_numpy(),
            np.datetime64(boundary_timestamp),
            side="right",
        )
    )


def make_temporal_windows(timestamps, split_config):
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    if timestamps.isna().any():
        raise ValueError("Temporal split timestamps contain missing values.")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Temporal split timestamps must be sorted ascending.")

    strategy = split_config.get("strategy", "expanding_window")
    if strategy not in {"expanding_window", "rolling_origin"}:
        raise ValueError(f"Unsupported temporal strategy: {strategy}")
    initial_train_rows = int(split_config["initial_train_rows"])
    validation_rows = int(split_config["validation_rows"])
    test_rows = int(split_config["test_rows"])
    step_rows = int(split_config.get("step_rows", test_rows))
    max_windows = int(split_config.get("max_windows", 1000000))
    include_partial = bool(split_config.get("include_partial_test", False))
    min_test_rows = int(split_config.get("min_test_rows", test_rows))
    rolling_train_rows = int(split_config.get("rolling_train_rows", initial_train_rows))

    windows = []
    train_end = _timestamp_group_end(timestamps, initial_train_rows)
    for window_id in range(max_windows):
        validation_end = _timestamp_group_end(timestamps, train_end + validation_rows)
        if validation_end >= len(timestamps):
            break
        full_test_end = validation_end + test_rows
        if full_test_end <= len(timestamps):
            test_end = _timestamp_group_end(timestamps, full_test_end)
        elif include_partial and len(timestamps) - validation_end >= min_test_rows:
            test_end = len(timestamps)
        else:
            break

        train_start = 0
        if strategy == "rolling_origin":
            train_start = max(0, train_end - rolling_train_rows)
            train_start = _timestamp_group_end(timestamps, train_start)
        windows.append(
            TemporalWindow(
                window_id=window_id,
                train_indices=np.arange(train_start, train_end),
                validation_indices=np.arange(train_end, validation_end),
                test_indices=np.arange(validation_end, test_end),
            )
        )
        next_train_end = _timestamp_group_end(timestamps, train_end + step_rows)
        if next_train_end <= train_end:
            break
        train_end = next_train_end

    if not windows:
        raise ValueError("Temporal split configuration produced no evaluable windows.")
    return windows


def _iso_timestamp(value):
    return pd.Timestamp(value).isoformat()


def fit_temporal_candidate(config, candidate, X_train, y_train, timestamps, seed):
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    fitted = fit_candidate(config, candidate, X_train, y_train, seed)
    metadata = {
        **fitted.fit_metadata,
        "model_fit_start": _iso_timestamp(timestamps.iloc[0]),
        "model_fit_end": _iso_timestamp(timestamps.iloc[-1]),
        "calibration_rows": int(fitted.fit_metadata["calibration_oof_rows"]),
        "calibration_start": None,
        "calibration_end": None,
        "features_after_selection": len(fitted.preprocessor.feature_names_),
    }
    return TemporalFittedCandidate(
        fitted.preprocessor,
        fitted.model,
        fitted.calibrator,
        metadata,
    )


def _configured_thresholds(config, scores):
    return threshold_candidates(scores, config["selection"]["thresholds"])


def select_window_procedure(config, X_train, y_train, train_timestamps, X_validation, y_validation, window_id):
    costs = config["selection"]["utility"]
    max_review_rate = config["selection"].get("max_review_rate")
    candidates = build_candidates(config)
    rows = []
    fitted_by_id = {}
    validation_scores_by_id = {}
    for candidate_index, candidate in enumerate(candidates):
        row = candidate.as_dict()
        row.update({"window_id": window_id, "status": "success", "error_message": ""})
        try:
            fitted = fit_temporal_candidate(
                config,
                candidate,
                X_train,
                y_train,
                train_timestamps,
                seed=int(config["runtime"]["random_state"]) + window_id * 100 + candidate_index,
            )
            validation_scores = fitted.predict_scores(X_validation)
            selected_threshold, _ = select_operational_threshold(
                y_validation,
                validation_scores,
                _configured_thresholds(config, validation_scores),
                costs,
                max_review_rate=max_review_rate,
            )
            selected_threshold["threshold_search_method"] = config["selection"][
                "thresholds"
            ].get("method", "unique_scores")
            row.update({f"validation_{key}": value for key, value in selected_threshold.items()})
            row.update(fitted.fit_metadata)
            fitted_by_id[candidate.candidate_id] = fitted
            validation_scores_by_id[candidate.candidate_id] = validation_scores
        except Exception as exc:
            row.update({"status": "failed", "error_message": str(exc)})
        rows.append(row)

    successful = pd.DataFrame(rows)
    successful = successful[successful["status"] == "success"].copy()
    if successful.empty:
        messages = "; ".join(row["error_message"] for row in rows)
        raise RuntimeError(f"All temporal candidates failed in window {window_id}: {messages}")
    successful = successful.sort_values(
        [
            "validation_operational_cost",
            "validation_fn",
            "validation_average_precision",
            "candidate_id",
        ],
        ascending=[True, True, False, True],
    )
    selected_id = successful.iloc[0]["candidate_id"]
    for row in rows:
        row["selected"] = row["candidate_id"] == selected_id
    selected_candidate = next(candidate for candidate in candidates if candidate.candidate_id == selected_id)
    return (
        selected_candidate,
        fitted_by_id[selected_id],
        validation_scores_by_id[selected_id],
        rows,
    )


def _segment_summary(window_id, segment, indices, timestamps, y):
    segment_timestamps = timestamps.iloc[indices]
    segment_y = y.iloc[indices]
    return {
        "window_id": window_id,
        "segment": segment,
        "start_timestamp": _iso_timestamp(segment_timestamps.iloc[0]),
        "end_timestamp": _iso_timestamp(segment_timestamps.iloc[-1]),
        "rows": int(len(indices)),
        "fails": int(segment_y.sum()),
        "fail_rate": float(segment_y.mean()),
    }


def _cost_sensitivity_rows(
    config,
    y_validation,
    validation_scores,
    y_test,
    test_scores,
):
    rows = []
    for scenario in config["sensitivity"]["cost_scenarios"]:
        costs = {key: scenario[key] for key in ["escape_cost", "review_cost", "overkill_cost"]}
        selected, _ = select_operational_threshold(
            y_validation,
            validation_scores,
            _configured_thresholds(config, validation_scores),
            costs,
            max_review_rate=config["selection"].get("max_review_rate"),
        )
        test_row = score_operational_threshold(y_test, test_scores, selected["threshold"], costs)
        test_row.update(
            {
                "cost_scenario": scenario["name"],
                **costs,
                "validation_selected_threshold": selected["threshold"],
                "validation_cost_per_1000_wafers": selected["cost_per_1000_wafers"],
            }
        )
        rows.append(test_row)
    return rows


def evaluate_temporal_window(config, X, y, timestamps, source_row_ids, window):
    train = window.train_indices
    validation = window.validation_indices
    test = window.test_indices
    selected, fitted, validation_scores, selection_rows = select_window_procedure(
        config,
        X.iloc[train],
        y.iloc[train],
        timestamps.iloc[train],
        X.iloc[validation],
        y.iloc[validation],
        window.window_id,
    )
    selected_row = next(row for row in selection_rows if row["selected"])
    selected_threshold = float(selected_row["validation_threshold"])
    test_scores = fitted.predict_scores(X.iloc[test])
    test_metrics = score_operational_threshold(
        y.iloc[test],
        test_scores,
        selected_threshold,
        config["selection"]["utility"],
    )
    test_metrics.update(top_fraction_metrics(y.iloc[test], test_scores))
    training_prevalence = float(y.iloc[train].mean())
    test_metrics.update(calibration_metrics(y.iloc[test], test_scores, training_prevalence))
    test_metrics.update(selected.as_dict())
    test_metrics.update(
        {
            "window_id": window.window_id,
            "protocol": "temporal_primary",
            "selected_threshold": selected_threshold,
            "test_rows": len(test),
            "test_fails": int(y.iloc[test].sum()),
            "test_fail_rate": float(y.iloc[test].mean()),
            "prevalence_baseline_operational_cost": float(
                config["selection"]["utility"]["escape_cost"] * y.iloc[test].sum()
            ),
            "prevalence_baseline_cost_per_1000_wafers": float(
                config["selection"]["utility"]["escape_cost"]
                * y.iloc[test].sum()
                * 1000.0
                / len(test)
            ),
        }
    )

    y_pred = (test_scores >= selected_threshold).astype(int)
    predictions = []
    for position, sorted_index in enumerate(test):
        predictions.append(
            {
                "window_id": window.window_id,
                "protocol": "temporal_primary",
                "source_row_id": int(source_row_ids.iloc[sorted_index]),
                "timestamp": _iso_timestamp(timestamps.iloc[sorted_index]),
                "y_true": int(y.iloc[sorted_index]),
                "fail_score": float(test_scores[position]),
                "y_pred": int(y_pred[position]),
                "selected_threshold": selected_threshold,
                "candidate_id": selected.candidate_id,
                "prevalence_baseline_probability": training_prevalence,
            }
        )

    capacity_rows = capacity_utility_rows(
        y.iloc[test],
        test_scores,
        config["sensitivity"]["review_capacities"],
        config["selection"]["utility"],
    )
    sensitivity_rows = joint_sensitivity_rows(
        capacity_rows,
        config["sensitivity"]["prevalences"],
        config["sensitivity"]["cost_scenarios"],
    )
    cost_rows = _cost_sensitivity_rows(
        config,
        y.iloc[validation],
        validation_scores,
        y.iloc[test],
        test_scores,
    )
    for collection in [capacity_rows, sensitivity_rows, cost_rows]:
        for row in collection:
            row.update(
                {
                    "window_id": window.window_id,
                    "protocol": "temporal_primary",
                    "candidate_id": selected.candidate_id,
                }
            )

    return {
        "selection_rows": selection_rows,
        "test_metrics": test_metrics,
        "predictions": predictions,
        "capacity_rows": capacity_rows,
        "sensitivity_rows": sensitivity_rows,
        "cost_rows": cost_rows,
    }


def _aggregate_metrics(config, metric_rows):
    frame = pd.DataFrame(metric_rows)
    metrics = [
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
        "brier_score",
        "prevalence_baseline_brier_score",
        "brier_skill_score",
        "log_loss",
        "prevalence_baseline_log_loss",
        "calibration_intercept",
        "calibration_slope",
        "precision_at_top_5_percent",
        "recall_at_top_5_percent",
        "lift_at_top_5_percent",
        "precision_at_top_10_percent",
        "recall_at_top_10_percent",
        "lift_at_top_10_percent",
        "precision_at_top_20_percent",
        "recall_at_top_20_percent",
        "lift_at_top_20_percent",
    ]
    endpoint_map = endpoint_lookup(config["reporting"])
    rows = []
    for metric in metrics:
        values = pd.Series(frame[metric], dtype=float).dropna()
        endpoint = endpoint_map.get(
            metric,
            {
                "endpoint_role": "exploratory",
                "claim_class": "descriptive",
                "direction": "not_applicable",
            },
        )
        row = {
            "mean": float(values.mean()) if len(values) else float("nan"),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median": float(values.median()) if len(values) else float("nan"),
            "minimum": float(values.min()) if len(values) else float("nan"),
            "maximum": float(values.max()) if len(values) else float("nan"),
            "n": int(len(values)),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "summary_type": "descriptive_correlated_temporal_windows",
            "protocol": "temporal_primary",
            "metric": metric,
            "endpoint_role": endpoint["endpoint_role"],
            "claim_class": endpoint["claim_class"],
            "direction": endpoint["direction"],
        }
        rows.append(row)
    return rows


def temporal_statistical_inference_rows(config, prediction_rows):
    frame = pd.DataFrame(prediction_rows).copy()
    if frame.empty:
        raise ValueError("Temporal statistical inference requires test predictions.")
    costs = config["selection"]["utility"]
    y_true = frame["y_true"].to_numpy(dtype=int)
    y_pred = frame["y_pred"].to_numpy(dtype=int)
    scores = np.clip(frame["fail_score"].to_numpy(dtype=float), 1e-15, 1.0 - 1e-15)
    baseline_scores = np.clip(
        frame["prevalence_baseline_probability"].to_numpy(dtype=float),
        1e-15,
        1.0 - 1e-15,
    )
    selected_cost = (
        float(costs["escape_cost"]) * ((y_true == 1) & (y_pred == 0))
        + float(costs["review_cost"]) * y_pred
        + float(costs["overkill_cost"]) * ((y_true == 0) & (y_pred == 1))
    )
    baseline_cost = float(costs["escape_cost"]) * (y_true == 1)
    frame["cost_per_1000_wafers_difference"] = 1000.0 * (
        selected_cost - baseline_cost
    )
    frame["brier_score_difference"] = (
        (y_true - scores) ** 2 - (y_true - baseline_scores) ** 2
    )
    frame["log_loss_difference"] = (
        -(y_true * np.log(scores) + (1 - y_true) * np.log(1.0 - scores))
        + y_true * np.log(baseline_scores)
        + (1 - y_true) * np.log(1.0 - baseline_scores)
    )

    difference_columns = {
        "cost_per_1000_wafers": "cost_per_1000_wafers_difference",
        "brier_score": "brier_score_difference",
        "log_loss": "log_loss_difference",
    }
    duplicate_evaluations = int(len(frame) - frame["source_row_id"].nunique())
    grouped = (
        frame.sort_values(["timestamp", "window_id"])
        .groupby("source_row_id", as_index=False)
        .agg(
            timestamp=("timestamp", "min"),
            **{
                column: (column, "mean")
                for column in difference_columns.values()
            },
        )
        # The block bootstrap resamples contiguous rows, so rows that share a
        # timestamp need a defined order instead of one left to the sort algorithm.
        .sort_values(["timestamp", "source_row_id"], kind="mergesort")
    )
    inference_config = config["reporting"].get("inference", {})
    confidence = float(inference_config.get("confidence", 0.95))
    iterations = int(inference_config.get("n_iterations", 2000))
    block_length = inference_config.get("block_length")
    random_state = int(inference_config.get("random_state", 123))
    rows = []
    for index, spec in enumerate(endpoint_specs(config["reporting"])):
        if spec["endpoint_role"] == "exploratory":
            continue
        metric = spec["metric"]
        if metric not in difference_columns:
            raise ValueError(
                f"Temporal inferential endpoint {metric} has no paired per-row estimand."
            )
        inference = moving_block_paired_inference(
            grouped[difference_columns[metric]],
            confidence=confidence,
            n_iterations=iterations,
            block_length=block_length,
            random_state=random_state + index,
        )
        effect = inference["effect_estimate"]
        inference.update(
            {
                "protocol": "temporal_primary",
                "comparison": "selected_procedure_minus_prevalence_only_baseline",
                "metric": metric,
                "endpoint_role": spec["endpoint_role"],
                "claim_class": spec["claim_class"],
                "direction": spec["direction"],
                "effect_definition": "selected procedure - prevalence-only/no-review baseline",
                "effect_favors_selected": bool(
                    effect < 0.0 if spec["direction"] == "minimize" else effect > 0.0
                ),
                "confidence_level": confidence,
                "inference_unit": "unique_temporally_ordered_source_row",
                "duplicate_test_evaluations_collapsed": duplicate_evaluations,
            }
        )
        rows.append(inference)
    return apply_endpoint_multiplicity(rows)


def _plot_capacity_curve(rows, output_path):
    frame = pd.DataFrame(rows)
    figure, axis = plt.subplots(figsize=(8, 5))
    for window_id, group in frame.groupby("window_id"):
        group = group.sort_values("nominal_review_capacity")
        axis.plot(
            group["nominal_review_capacity"] * 100.0,
            group["utility_per_1000_wafers"],
            marker="o",
            alpha=0.65,
            label=f"window {window_id}",
        )
    mean_curve = frame.groupby("nominal_review_capacity", as_index=False)[
        "utility_per_1000_wafers"
    ].mean()
    axis.plot(
        mean_curve["nominal_review_capacity"] * 100.0,
        mean_curve["utility_per_1000_wafers"],
        color="black",
        linewidth=2.5,
        marker="s",
        label="window mean",
    )
    axis.axhline(0.0, color="grey", linewidth=1)
    axis.set_xlabel("Nominal review capacity (%)")
    axis.set_ylabel("Utility vs no review per 1,000 wafers")
    axis.set_title("Temporal capacity-utility curve")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _results_dir(config):
    configured = Path(config["outputs"]["results_dir"])
    path = configured if configured.is_absolute() else REPO_ROOT / configured
    allowed_root = (REPO_ROOT / "results" / "research_v3").resolve()
    path = path.resolve()
    try:
        path.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError("Temporal outputs must be under results/research_v3.") from exc
    return path


def placebo_shuffle_rows(X, y, source_row_ids, seed):
    """Shuffle rows for the exploratory shuffled-order control (plan E3).

    One permutation is applied to ``X``, ``y`` and ``source_row_ids`` so every
    row keeps its own features and label. The caller keeps the sorted
    timestamps unchanged and uses them only as position labels for the window
    split, so window sizes, costs and candidates stay as configured while the
    rows inside each window become a random sample instead of a time slice.
    """
    permutation = np.random.default_rng(int(seed)).permutation(len(y))
    return (
        X.iloc[permutation].reset_index(drop=True),
        y.iloc[permutation].reset_index(drop=True),
        source_row_ids.iloc[permutation].reset_index(drop=True),
    )


def run(config):
    results_dir = _results_dir(config)
    if any((results_dir / name).exists() for name in REQUIRED_OUTPUTS):
        raise FileExistsError(
            f"Refusing to overwrite an existing temporal run in {results_dir}. "
            "Choose a new results_dir."
        )
    recorder = start_run(
        config,
        REPO_ROOT,
        results_dir,
        protocol="temporal_primary",
    )

    X, y, timestamps = load_dataset_from_config(
        config["data"],
        REPO_ROOT,
        include_timestamps=True,
    )
    source_row_ids = pd.Series(np.arange(len(y)), name="source_row_id")
    order = np.argsort(timestamps.to_numpy(), kind="mergesort")
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    timestamps = timestamps.iloc[order].reset_index(drop=True)
    source_row_ids = source_row_ids.iloc[order].reset_index(drop=True)
    placebo_shuffle_seed = config["temporal_split"].get("placebo_shuffle_seed")
    if placebo_shuffle_seed is not None:
        X, y, source_row_ids = placebo_shuffle_rows(X, y, source_row_ids, placebo_shuffle_seed)
    windows = make_temporal_windows(timestamps, config["temporal_split"])

    summary_rows = []
    drift_rows = []
    selection_rows = []
    prediction_rows = []
    metric_rows = []
    capacity_rows = []
    sensitivity_rows = []
    cost_rows = []
    for window in windows:
        print(f"[temporal window {window.window_id + 1}/{len(windows)}] selecting on past validation")
        for segment, indices in [
            ("train", window.train_indices),
            ("validation", window.validation_indices),
            ("test", window.test_indices),
        ]:
            summary = _segment_summary(window.window_id, segment, indices, timestamps, y)
            if segment == "train":
                summary["drift_reference"] = True
            else:
                feature_rows = feature_drift_rows(X.iloc[window.train_indices], X.iloc[indices])
                for row in feature_rows:
                    row.update(
                        {
                            "window_id": window.window_id,
                            "reference_segment": "train",
                            "comparison_segment": segment,
                        }
                    )
                drift_rows.extend(feature_rows)
                summary.update(summarize_feature_drift(feature_rows))
                summary["drift_reference"] = False
            summary_rows.append(summary)

        output = evaluate_temporal_window(
            config,
            X,
            y,
            timestamps,
            source_row_ids,
            window,
        )
        selection_rows.extend(output["selection_rows"])
        prediction_rows.extend(output["predictions"])
        metric_rows.append(output["test_metrics"])
        capacity_rows.extend(output["capacity_rows"])
        sensitivity_rows.extend(output["sensitivity_rows"])
        cost_rows.extend(output["cost_rows"])

    pd.DataFrame(summary_rows).to_csv(results_dir / "window_summary.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(results_dir / "feature_drift.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(results_dir / "validation_selection.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(results_dir / "temporal_test_predictions.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(results_dir / "temporal_test_metrics.csv", index=False)
    pd.DataFrame(capacity_rows).to_csv(results_dir / "capacity_utility_curve.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(results_dir / "cost_threshold_sensitivity.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(results_dir / "sensitivity_analysis.csv", index=False)
    pd.DataFrame(_aggregate_metrics(config, metric_rows)).to_csv(
        results_dir / "aggregate_metrics.csv", index=False
    )
    pd.DataFrame(temporal_statistical_inference_rows(config, prediction_rows)).to_csv(
        results_dir / "statistical_inference.csv", index=False
    )
    _plot_capacity_curve(capacity_rows, results_dir / "capacity_utility_curve.png")
    primary_endpoint = endpoint_specs(config["reporting"])[0]
    metadata = {
        "protocol": "temporal_primary",
        "protocol_version": config["project"]["protocol_version"],
        "git_sha": recorder.git["sha"],
        "git_dirty": recorder.git["dirty"],
        "config_sha256": recorder.config_sha256,
        "window_count": len(windows),
        "candidate_count": len(build_candidates(config)),
        "timestamp_is_model_feature": False,
        "unique_primary_endpoint": primary_endpoint["metric"],
        "primary_claim_class": primary_endpoint["claim_class"],
        "secondary_multiplicity_correction": "holm",
        "temporal_rows_treated_as_iid": False,
        "inference_method": "paired_moving_block_bootstrap",
        "secondary_random_benchmark_entry_point": "run_experiment.py",
    }
    if placebo_shuffle_seed is not None:
        # Only exploratory shuffled-order runs get this column; formal outputs keep their schema.
        metadata["placebo_shuffle_seed"] = int(placebo_shuffle_seed)
    pd.DataFrame([metadata]).to_csv(results_dir / "run_metadata.csv", index=False)
    recorder.complete(metadata)
    print(f"Temporal evaluation completed. Artifacts saved to {results_dir}.")
    return results_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run deployment-like temporal SECOM evaluation.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--results-dir")
    return parser.parse_args(argv)


def apply_cli_overrides(config, args):
    config = copy.deepcopy(config)
    if args.smoke_test:
        config["temporal_split"].update(
            {
                "initial_train_rows": 700,
                "validation_rows": 200,
                "test_rows": 200,
                "step_rows": 200,
                "max_windows": 2,
                "include_partial_test": False,
            }
        )
        config["search_space"]["feature_selection_k"] = [40]
        config["search_space"]["calibration_methods"] = ["sigmoid"]
        config["search_space"]["models"] = {
            "logistic_regression": {
                "strategies": ["class_weight"],
                "hyperparameters": [{"C": 1.0, "solver": "liblinear"}],
            }
        }
        config["reporting"]["bootstrap"]["n_iterations"] = 100
        config["outputs"]["results_dir"] = "results/research_v3/temporal_smoke"
    if args.results_dir:
        config["outputs"]["results_dir"] = args.results_dir
    return config


def main(argv=None):
    args = parse_args(argv)
    config = apply_cli_overrides(load_config(args.config), args)
    run(config)


if __name__ == "__main__":
    main()
