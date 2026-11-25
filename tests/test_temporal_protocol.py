import copy

import numpy as np
import pandas as pd
import pytest

import experiments.temporal_protocol as temporal_protocol
from experiments.data_pipeline import LeakageSafePreprocessor, load_raw_secom_dataset
from experiments.operational_metrics import (
    action_outcome_utility,
    joint_sensitivity_rows,
    select_operational_threshold,
    top_fraction_metrics,
)
from experiments.statistical_inference import moving_block_paired_inference
from experiments.temporal_drift import feature_drift_rows, summarize_feature_drift
from experiments.temporal_protocol import (
    _results_dir,
    evaluate_temporal_window,
    fit_temporal_candidate,
    make_temporal_windows,
    placebo_shuffle_rows,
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


def window_test_config():
    """Temporal test config plus the sensitivity block that full window evaluation needs."""
    config = temporal_test_config()
    config["sensitivity"] = {
        "prevalences": [0.1],
        "review_capacities": [0.0, 0.2],
        "cost_scenarios": [
            {"name": "default", "escape_cost": 20, "review_cost": 2, "overkill_cost": 3}
        ],
    }
    return config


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


def _alter_test_segment(X, y, test_indices):
    """Flip every test label and shift every test feature by +1000."""
    changed_X = X.copy()
    changed_X.iloc[test_indices] = changed_X.iloc[test_indices] + 1000.0
    changed_y = y.copy()
    changed_y.iloc[test_indices] = 1 - changed_y.iloc[test_indices]
    return changed_X, changed_y


def _assert_locked_selection_ignores_test_segment(X, y, timestamps, source_row_ids):
    config = window_test_config()
    window = make_temporal_windows(timestamps, config["temporal_split"])[0]
    test = window.test_indices
    changed_X, changed_y = _alter_test_segment(X, y, test)

    # The altered inputs really differ on the test segment and only there.
    assert not changed_y.iloc[test].equals(y.iloc[test])
    assert changed_y.drop(index=test).equals(y.drop(index=test))
    pd.testing.assert_frame_equal(changed_X.drop(index=test), X.drop(index=test))

    original = evaluate_temporal_window(config, X, y, timestamps, source_row_ids, window)
    changed = evaluate_temporal_window(config, changed_X, changed_y, timestamps, source_row_ids, window)

    pd.testing.assert_frame_equal(
        pd.DataFrame(original["selection_rows"]),
        pd.DataFrame(changed["selection_rows"]),
    )
    assert original["test_metrics"]["selected_threshold"] == changed["test_metrics"]["selected_threshold"]
    assert original["test_metrics"]["candidate_id"] == changed["test_metrics"]["candidate_id"]
    # Only the test-segment results may change.
    assert original["test_metrics"]["test_fails"] != changed["test_metrics"]["test_fails"]


def test_future_test_labels_cannot_change_locked_temporal_selection():
    """A1: altering the future test segment must not change the locked selection.

    An earlier version of this test built a changed label vector but never passed
    it to any function, so it only checked reproducibility. This version runs the
    whole window evaluation twice; the second run flips every test label and
    shifts every test feature, so a leak through labels or features would show.
    """
    X, y, timestamps = synthetic_temporal_data()
    source_row_ids = pd.Series(np.arange(len(y)), name="source_row_id")

    _assert_locked_selection_ignores_test_segment(X, y, timestamps, source_row_ids)


def test_window_preprocessing_is_fit_on_training_rows_only(monkeypatch):
    """A3 (temporal): later segments, even when altered, never reach a preprocessing fit."""
    config = window_test_config()
    X, y, timestamps = synthetic_temporal_data()
    source_row_ids = pd.Series(np.arange(len(y)), name="source_row_id")
    window = make_temporal_windows(timestamps, config["temporal_split"])[0]
    later = np.concatenate([window.validation_indices, window.test_indices])
    changed_X = X.copy()
    changed_X.iloc[later] = changed_X.iloc[later] * 50.0 + 1000.0

    fits = []
    original_fit_transform = LeakageSafePreprocessor.fit_transform

    def recording_fit_transform(self, X_fit, y_fit):
        result = original_fit_transform(self, X_fit, y_fit)
        fits.append(
            (
                list(X_fit.index),
                self.imputer.statistics_.copy(),
                self.scaler.mean_.copy(),
                self.scaler.scale_.copy(),
                list(self.feature_names_),
            )
        )
        return result

    monkeypatch.setattr(LeakageSafePreprocessor, "fit_transform", recording_fit_transform)
    evaluate_temporal_window(config, X, y, timestamps, source_row_ids, window)
    original_fits = list(fits)
    fits.clear()
    evaluate_temporal_window(config, changed_X, y, timestamps, source_row_ids, window)
    changed_fits = list(fits)

    # fit_candidate resets the index, so fit rows are positions inside the train segment.
    train_positions = set(range(len(window.train_indices)))
    assert len(original_fits) == len(changed_fits) > 0
    for before, after in zip(original_fits, changed_fits):
        assert set(before[0]).issubset(train_positions)
        assert before[0] == after[0]
        for left, right in zip(before[1:4], after[1:4]):
            np.testing.assert_array_equal(left, right)
        assert before[4] == after[4]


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


def _tied_prediction_rows():
    """Prediction rows where every timestamp is shared by two rows out of id order."""
    rng = np.random.default_rng(3)
    n_rows = 40
    source_row_ids = rng.permutation(n_rows)
    rows = []
    for position, row_id in enumerate(source_row_ids):
        score = float(rng.uniform(0.01, 0.99))
        rows.append(
            {
                "source_row_id": int(row_id),
                "timestamp": (pd.Timestamp("2026-01-01") + pd.Timedelta(hours=position // 2)).isoformat(),
                "window_id": 0,
                "y_true": int(rng.uniform() < 0.3),
                "y_pred": int(score >= 0.5),
                "fail_score": score,
                "prevalence_baseline_probability": 0.25,
            }
        )
    return rows


def test_temporal_inference_orders_timestamp_ties_by_source_row_id():
    """A4: input row order must not matter, and ties are ordered by source_row_id."""
    config = temporal_test_config()
    rows = _tied_prediction_rows()
    shuffled = [rows[index] for index in np.random.default_rng(8).permutation(len(rows))]

    result = pd.DataFrame(temporal_statistical_inference_rows(config, rows))
    result_shuffled = pd.DataFrame(temporal_statistical_inference_rows(config, shuffled))
    pd.testing.assert_frame_equal(result, result_shuffled, check_exact=True)

    # Recompute the primary endpoint in the documented order: timestamp, then source_row_id.
    costs = config["selection"]["utility"]
    frame = pd.DataFrame(rows).sort_values(["timestamp", "source_row_id"], kind="mergesort")
    y_true = frame["y_true"].to_numpy()
    y_pred = frame["y_pred"].to_numpy()
    selected_cost = (
        costs["escape_cost"] * ((y_true == 1) & (y_pred == 0))
        + costs["review_cost"] * y_pred
        + costs["overkill_cost"] * ((y_true == 0) & (y_pred == 1))
    )
    differences = 1000.0 * (selected_cost - costs["escape_cost"] * (y_true == 1))
    inference = config["reporting"]["inference"]
    expected = moving_block_paired_inference(
        differences,
        confidence=inference["confidence"],
        n_iterations=inference["n_iterations"],
        block_length=inference["block_length"],
        random_state=inference["random_state"],
    )
    primary = result.iloc[0]
    assert primary["metric"] == "cost_per_1000_wafers"
    for key in ["effect_estimate", "ci_lower", "ci_upper", "raw_p_value"]:
        assert primary[key] == expected[key]


def _shuffled_input_data():
    """Synthetic temporal data given to run() in a non-chronological row order."""
    X, y, timestamps = synthetic_temporal_data()
    order = np.random.default_rng(5).permutation(len(y))
    return (
        X.iloc[order].reset_index(drop=True),
        y.iloc[order].reset_index(drop=True),
        timestamps.iloc[order].reset_index(drop=True),
    )


class _StopAfterFirstWindow(Exception):
    pass


def _rows_seen_by_first_window(monkeypatch, tmp_path, config, X, y, timestamps):
    """Run run() with stubs up to the first window and return the rows it would evaluate."""
    captured = {}

    def capture(config_arg, X_run, y_run, timestamps_run, source_row_ids_run, window):
        captured.update(X=X_run, y=y_run, timestamps=timestamps_run, ids=source_row_ids_run)
        raise _StopAfterFirstWindow

    monkeypatch.setattr(temporal_protocol, "_results_dir", lambda config_arg: tmp_path)
    monkeypatch.setattr(temporal_protocol, "start_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        temporal_protocol,
        "load_dataset_from_config",
        lambda *args, **kwargs: (X.copy(), y.copy(), timestamps.copy()),
    )
    monkeypatch.setattr(temporal_protocol, "evaluate_temporal_window", capture)
    with pytest.raises(_StopAfterFirstWindow):
        temporal_protocol.run(config)
    return captured


def test_run_without_placebo_seed_keeps_chronological_row_order(monkeypatch, tmp_path):
    """E3 test 3: without placebo_shuffle_seed the row order is the stable timestamp sort."""
    X, y, timestamps = _shuffled_input_data()
    config = window_test_config()
    config["data"] = {}
    assert "placebo_shuffle_seed" not in config["temporal_split"]

    seen = _rows_seen_by_first_window(monkeypatch, tmp_path, config, X, y, timestamps)

    expected_order = np.argsort(timestamps.to_numpy(), kind="mergesort")
    np.testing.assert_array_equal(seen["ids"].to_numpy(), expected_order)
    pd.testing.assert_frame_equal(seen["X"], X.iloc[expected_order].reset_index(drop=True))
    pd.testing.assert_series_equal(seen["y"], y.iloc[expected_order].reset_index(drop=True))
    assert seen["timestamps"].is_monotonic_increasing


def test_run_with_placebo_seed_permutes_rows_together(monkeypatch, tmp_path):
    """E3 test 4: one permutation for X, y and ids; timestamps stay sorted; seed is reproducible."""
    X, y, timestamps = _shuffled_input_data()
    config = window_test_config()
    config["data"] = {}
    config["temporal_split"]["placebo_shuffle_seed"] = 4

    seen = _rows_seen_by_first_window(monkeypatch, tmp_path, config, X, y, timestamps)
    again = _rows_seen_by_first_window(monkeypatch, tmp_path, copy.deepcopy(config), X, y, timestamps)

    ids = seen["ids"].to_numpy()
    assert sorted(ids) == list(range(len(y)))
    assert not np.array_equal(ids, np.argsort(timestamps.to_numpy(), kind="mergesort"))
    # Every position still holds one original row: features, label and id agree.
    pd.testing.assert_frame_equal(seen["X"], X.iloc[ids].reset_index(drop=True))
    pd.testing.assert_series_equal(seen["y"], y.iloc[ids].reset_index(drop=True))
    assert seen["timestamps"].is_monotonic_increasing
    np.testing.assert_array_equal(ids, again["ids"].to_numpy())
    # Test segments never share a row, so a source_row_id is predicted at most once per window.
    for window in make_temporal_windows(seen["timestamps"], config["temporal_split"]):
        assert len(set(ids[window.test_indices])) == len(window.test_indices)


def test_future_test_labels_cannot_change_selection_after_placebo_shuffle():
    """E3 test 5: the A1 leakage check still holds after shuffling rows."""
    X, y, timestamps = synthetic_temporal_data()
    source_row_ids = pd.Series(np.arange(len(y)), name="source_row_id")
    X, y, source_row_ids = placebo_shuffle_rows(X, y, source_row_ids, seed=11)

    _assert_locked_selection_ignores_test_segment(X, y, timestamps, source_row_ids)
