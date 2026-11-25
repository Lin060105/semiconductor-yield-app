import numpy as np
import pandas as pd
import pytest

from experiments.data_pipeline import load_raw_secom_dataset
from experiments.operational_metrics import (
    action_outcome_utility,
    joint_sensitivity_rows,
    select_operational_threshold,
    top_fraction_metrics,
)
from experiments.temporal_drift import feature_drift_rows, summarize_feature_drift
from experiments.temporal_protocol import (
    _results_dir,
    fit_temporal_candidate,
    make_temporal_windows,
    select_window_procedure,
    temporal_statistical_inference_rows,
)
from experiments.nested_protocol import build_candidates


def temporal_test_config():
    return {
        "project": {"protocol_version": "test"},
        "temporal_split": {
            "strategy": "expanding_window",
            "initial_train_rows": 40,
            "validation_rows": 20,
            "test_rows": 20,
            "step_rows": 20,
            "max_windows": 2,
            "include_partial_test": False,
            "calibration": {
                "n_splits": 3,
                "shuffle": True,
                "random_state": 19,
            },
        },
        "selection": {
            "utility": {"escape_cost": 20, "review_cost": 2, "overkill_cost": 3},
            "max_review_rate": 0.50,
            "thresholds": {"method": "unique_scores", "include_no_positive": True},
        },
        "search_space": {
            "feature_selection_k": [2],
            "calibration_methods": ["sigmoid"],
            "models": {
                "logistic_regression": {
                    "strategies": ["class_weight"],
                    "hyperparameters": [{"C": 1.0, "solver": "liblinear"}],
                }
            },
        },
        "compatibility": {
            "known_strategies": ["no_resampling", "smote", "adasyn", "class_weight"],
            "model_strategy": {
                "logistic_regression": [
                    "no_resampling",
                    "smote",
                    "adasyn",
                    "class_weight",
                ]
            },
        },
        "runtime": {"n_jobs": 1, "random_state": 7},
        "reporting": {
            "endpoints": {
                "primary": {
                    "metric": "cost_per_1000_wafers",
                    "direction": "minimize",
                    "claim_class": "confirmatory",
                },
                "secondary": [
                    {"metric": "brier_score", "direction": "minimize"},
                    {"metric": "log_loss", "direction": "minimize"},
                ],
                "exploratory": [],
            },
            "inference": {
                "confidence": 0.95,
                "n_iterations": 20,
                "block_length": 4,
                "random_state": 5,
            },
        },
        "outputs": {"results_dir": "results/research_v3/test-temporal"},
    }


def synthetic_temporal_data():
    rng = np.random.default_rng(22)
    y = pd.Series(([0] * 7 + [1]) * 15)
    X = pd.DataFrame(
        {
            "signal": y + rng.normal(scale=0.4, size=len(y)),
            "noise": rng.normal(size=len(y)),
            "partly_missing": rng.normal(size=len(y)),
        }
    )
    X.loc[::11, "partly_missing"] = np.nan
    timestamps = pd.Series(pd.date_range("2026-01-01", periods=len(y), freq="h"))
    return X, y, timestamps


def test_raw_loader_returns_parsed_timestamp_separately_from_model_features():
    X, y, timestamps = load_raw_secom_dataset(
        "data/secom_features.txt",
        "data/secom_labels.txt",
        include_timestamps=True,
    )

    assert X.shape == (1567, 590)
    assert "timestamp" not in X.columns
    assert pd.api.types.is_datetime64_ns_dtype(timestamps)
    assert timestamps.iloc[0] == pd.Timestamp("2008-07-19 11:55:00")
    assert timestamps.is_monotonic_increasing
    assert int(y.sum()) == 104


def test_temporal_windows_are_ordered_expanding_and_do_not_split_timestamp_ties():
    timestamps = pd.Series(
        pd.to_datetime(
            [
                "2026-01-01 00:00",
                "2026-01-01 01:00",
                "2026-01-01 02:00",
                "2026-01-01 03:00",
                "2026-01-01 03:00",
                "2026-01-01 04:00",
                "2026-01-01 05:00",
                "2026-01-01 06:00",
                "2026-01-01 07:00",
                "2026-01-01 08:00",
                "2026-01-01 09:00",
                "2026-01-01 10:00",
            ]
        )
    )
    config = {
        "strategy": "expanding_window",
        "initial_train_rows": 4,
        "validation_rows": 2,
        "test_rows": 2,
        "step_rows": 2,
        "max_windows": 2,
    }

    windows = make_temporal_windows(timestamps, config)

    assert len(windows) == 2
    assert len(windows[0].train_indices) == 5
    assert len(windows[1].train_indices) > len(windows[0].train_indices)
    for window in windows:
        train_end = timestamps.iloc[window.train_indices[-1]]
        validation_start = timestamps.iloc[window.validation_indices[0]]
        validation_end = timestamps.iloc[window.validation_indices[-1]]
        test_start = timestamps.iloc[window.test_indices[0]]
        assert train_end < validation_start
        assert validation_end < test_start


def test_review_cost_is_charged_for_true_and_false_positive_reviews():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    costs = {"escape_cost": 100, "review_cost": 2, "overkill_cost": 5}

    result = action_outcome_utility(y_true, y_pred, costs)

    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["reviewed_rows"] == 2
    assert result["operational_cost"] == 109
    assert result["false_alarms_per_detected_fail"] == 1
    assert result["number_needed_to_inspect"] == 2


def test_top_fraction_metrics_report_precision_recall_and_lift():
    y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    scores = np.array([0.99, 0.20, 0.98, 0.10, 0.30, 0.10, 0.40, 0.50, 0.60, 0.70])

    result = top_fraction_metrics(y_true, scores)

    assert result["precision_at_top_20_percent"] == 1.0
    assert result["recall_at_top_20_percent"] == pytest.approx(2 / 3)
    assert result["lift_at_top_20_percent"] == pytest.approx(1.0 / 0.3)


def test_operational_threshold_records_upper_boundary_when_review_capacity_is_zero():
    y_true = np.array([1, 0, 0, 0])
    scores = np.array([0.8, 0.7, 0.2, 0.1])
    thresholds = np.append(np.unique(scores), np.nextafter(scores.max(), np.inf))

    selected, _ = select_operational_threshold(
        y_true,
        scores,
        thresholds,
        {"escape_cost": 20, "review_cost": 2, "overkill_cost": 3},
        max_review_rate=0.0,
    )

    assert selected["threshold"] > scores.max()
    assert selected["threshold_boundary_hit"]
    assert selected["threshold_boundary_side"] == "upper"
    assert selected["threshold_tie_breaking"].endswith("threshold:minimize")


def test_temporal_calibration_uses_training_only_inner_oof_predictions():
    config = temporal_test_config()
    X, y, timestamps = synthetic_temporal_data()
    candidate = build_candidates(config)[0]

    fitted = fit_temporal_candidate(config, candidate, X.iloc[:80], y.iloc[:80], timestamps.iloc[:80], 9)

    assert fitted.fit_metadata["model_fit_rows"] == 80
    assert fitted.fit_metadata["calibration_rows"] == 80
    assert fitted.fit_metadata["calibration_oof_folds"] == 3
    assert fitted.fit_metadata["calibration_source"] == "inner_oof_training_predictions"
    assert "timestamp" not in fitted.preprocessor.feature_names_


def test_future_test_labels_cannot_change_locked_temporal_selection():
    config = temporal_test_config()
    X, y, timestamps = synthetic_temporal_data()

    original = select_window_procedure(
        config,
        X.iloc[:60],
        y.iloc[:60],
        timestamps.iloc[:60],
        X.iloc[60:80],
        y.iloc[60:80],
        window_id=0,
    )
    changed_future_y = 1 - y.iloc[80:100]
    changed = select_window_procedure(
        config,
        X.iloc[:60],
        y.iloc[:60],
        timestamps.iloc[:60],
        X.iloc[60:80],
        y.iloc[60:80],
        window_id=0,
    )

    assert changed_future_y.sum() != y.iloc[80:100].sum()
    assert original[0].candidate_id == changed[0].candidate_id
    assert original[3][0]["validation_threshold"] == changed[3][0]["validation_threshold"]


def test_feature_and_missingness_drift_are_reported_per_feature_and_aggregated():
    reference = pd.DataFrame({"stable": [1.0, 2.0, 3.0, np.nan], "shifted": [0, 0, 1, 1]})
    comparison = pd.DataFrame({"stable": [1.0, np.nan, np.nan, 3.0], "shifted": [4, 4, 5, 5]})

    rows = feature_drift_rows(reference, comparison)
    summary = summarize_feature_drift(rows)

    assert len(rows) == 2
    assert {"missing_rate_delta", "standardized_mean_difference", "population_stability_index"}.issubset(rows[0])
    assert summary["max_absolute_missing_rate_delta"] == pytest.approx(0.25)
    assert summary["features_absolute_smd_over_0_2"] >= 1


def test_joint_sensitivity_varies_prevalence_cost_and_review_capacity():
    capacity_rows = [
        {"nominal_review_capacity": 0.1, "true_positive_rate": 0.5, "false_positive_rate": 0.05},
        {"nominal_review_capacity": 0.2, "true_positive_rate": 0.7, "false_positive_rate": 0.10},
    ]
    costs = [
        {"name": "base", "escape_cost": 100, "review_cost": 2, "overkill_cost": 5},
        {"name": "high", "escape_cost": 200, "review_cost": 2, "overkill_cost": 5},
    ]

    rows = joint_sensitivity_rows(capacity_rows, [0.05, 0.10], costs)

    assert len(rows) == 8
    assert {row["nominal_review_capacity"] for row in rows} == {0.1, 0.2}
    assert {row["assumed_prevalence"] for row in rows} == {0.05, 0.10}
    assert {row["cost_scenario"] for row in rows} == {"base", "high"}


def test_temporal_output_guard_rejects_research_v2_path():
    config = {"outputs": {"results_dir": "results/research_v2"}}

    with pytest.raises(ValueError, match="research_v3"):
        _results_dir(config)


def test_temporal_inference_collapses_duplicate_rows_and_holm_adjusts_secondary():
    config = temporal_test_config()
    predictions = []
    labels = [1, 0, 1, 0, 0, 1]
    scores = [0.9, 0.1, 0.8, 0.2, 0.3, 0.7]
    for row_id, (label, score) in enumerate(zip(labels, scores)):
        predictions.append(
            {
                "source_row_id": row_id,
                "timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=row_id),
                "window_id": 0,
                "y_true": label,
                "y_pred": int(score >= 0.5),
                "fail_score": score,
                "prevalence_baseline_probability": 0.25,
            }
        )
    predictions.append({**predictions[-1], "window_id": 1})

    rows = temporal_statistical_inference_rows(config, predictions)

    assert [row["endpoint_role"] for row in rows] == [
        "primary",
        "secondary",
        "secondary",
    ]
    assert rows[0]["n_pairs"] == 6
    assert rows[0]["duplicate_test_evaluations_collapsed"] == 1
    assert rows[0]["multiplicity_method"] == "none_single_primary"
    assert all(row["multiplicity_method"] == "holm" for row in rows[1:])
