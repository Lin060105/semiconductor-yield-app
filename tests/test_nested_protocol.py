import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from experiments.data_pipeline import LeakageSafePreprocessor
from experiments.nested_protocol import (
    ScoreCalibrator,
    build_candidates,
    choose_threshold,
    evaluate_outer_fold,
    make_inner_splitter,
    make_outer_splits,
    statistical_inference_rows,
    validate_model_strategy,
)
from experiments.metrics import threshold_candidates


def nested_test_config():
    return {
        "split": {
            "outer_cv": {
                "type": "repeated_stratified_kfold",
                "n_splits": 3,
                "n_repeats": 2,
                "random_state": 11,
            },
            "inner_cv": {
                "type": "stratified_kfold",
                "n_splits": 2,
                "shuffle": True,
                "random_state": 17,
            },
            "calibration": {
                "n_splits": 3,
                "shuffle": True,
                "random_state": 23,
            },
        },
        "selection": {
            "primary_metric": "cost_per_sample",
            "primary_direction": "minimize",
            "cost": {"false_negative": 20, "false_positive": 2},
            "thresholds": {"method": "unique_scores", "include_no_positive": True},
            "tie_breaking": [
                {"metric": "false_negative_rate", "direction": "minimize"},
                {"metric": "average_precision", "direction": "maximize"},
                {"metric": "threshold", "direction": "minimize"},
            ],
            "final_tie_breaker": "candidate_id",
            "primary_baseline": {
                "model_name": "logistic_regression",
                "imbalance_strategy": "no_resampling",
                "feature_selection_k": 2,
                "hyperparameters": {"C": 1.0, "solver": "liblinear"},
                "calibration": "none",
            },
        },
        "search_space": {
            "feature_selection_k": [2],
            "calibration_methods": ["none"],
            "models": {
                "logistic_regression": {
                    "strategies": ["no_resampling"],
                    "hyperparameters": [
                        {"C": 0.1, "solver": "liblinear"},
                        {"C": 1.0, "solver": "liblinear"},
                    ],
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
                ],
                "balanced_random_forest": ["no_resampling"],
            },
        },
        "runtime": {"n_jobs": 1},
        "reporting": {
            "endpoints": {
                "primary": {
                    "metric": "cost_per_sample",
                    "direction": "minimize",
                    "claim_class": "confirmatory",
                },
                "secondary": [
                    {
                        "metric": "average_precision",
                        "direction": "maximize",
                        "claim_class": "exploratory",
                    }
                ],
                "exploratory": [],
            },
            "inference": {"confidence": 0.95, "secondary_correction": "holm"},
            "bootstrap": {"confidence": 0.95, "n_iterations": 20, "random_state": 5}
        },
        "outputs": {"results_dir": "results/research_v3/test-only"},
    }


def synthetic_dataset():
    rng = np.random.default_rng(101)
    y = np.array([0] * 90 + [1] * 30)
    signal = y + rng.normal(scale=0.7, size=len(y))
    X = pd.DataFrame(
        {
            "signal": signal,
            "noise_1": rng.normal(size=len(y)),
            "noise_2": rng.normal(size=len(y)),
            "noise_3": rng.normal(size=len(y)),
        }
    )
    return X, pd.Series(y)


def test_configured_outer_and_inner_cv_values_control_splitters():
    config = nested_test_config()
    X, y = synthetic_dataset()

    assert len(make_outer_splits(config, X, y)) == 6
    assert make_inner_splitter(config, outer_fold=0).get_n_splits() == 2

    changed = copy.deepcopy(config)
    changed["split"]["outer_cv"]["n_splits"] = 4
    changed["split"]["outer_cv"]["n_repeats"] = 1
    changed["split"]["inner_cv"]["n_splits"] = 3

    assert len(make_outer_splits(changed, X, y)) == 4
    assert make_inner_splitter(changed, outer_fold=0).get_n_splits() == 3


def test_compatibility_matrix_rejects_no_op_model_strategy_pair():
    config = nested_test_config()

    with pytest.raises(ValueError, match="Rejected incompatible or no-op combination"):
        validate_model_strategy(config, "balanced_random_forest", "class_weight")


def test_outer_test_label_changes_cannot_change_locked_selection():
    config = nested_test_config()
    X, y = synthetic_dataset()
    train_indices, test_indices = make_outer_splits(config, X, y)[0]
    candidates = build_candidates(config)

    original = evaluate_outer_fold(
        config,
        X,
        y,
        train_indices,
        test_indices,
        outer_fold=0,
        candidates=candidates,
    )
    changed_y = y.copy()
    changed_y.iloc[test_indices] = 1 - changed_y.iloc[test_indices]
    changed = evaluate_outer_fold(
        config,
        X,
        changed_y,
        train_indices,
        test_indices,
        outer_fold=0,
        candidates=candidates,
    )

    selection_columns = [
        "evaluation_role",
        "model_name",
        "imbalance_strategy",
        "feature_selection_k",
        "hyperparameters",
        "calibration",
        "selected_threshold",
    ]
    original_selection = pd.DataFrame(original["selections"])[selection_columns]
    changed_selection = pd.DataFrame(changed["selections"])[selection_columns]
    pd.testing.assert_frame_equal(original_selection, changed_selection)


def test_unique_score_threshold_search_records_lower_boundary_and_tie_rule():
    config = nested_test_config()
    y_true = np.array([1, 0])
    scores = np.array([0.1, 0.9])

    selected = choose_threshold(config, y_true, scores)

    assert selected["threshold"] == pytest.approx(0.1)
    assert selected["threshold_candidate_count"] == 3
    assert selected["threshold_boundary_hit"]
    assert selected["threshold_boundary_side"] == "lower"
    assert selected["threshold_search_method"] == "unique_scores"
    assert selected["threshold_tie_breaking"].startswith("cost_per_sample:minimize")


def test_threshold_grid_rejects_coarse_research_v3_step():
    with pytest.raises(ValueError, match="too coarse"):
        threshold_candidates(
            np.array([0.1, 0.9]),
            {"method": "grid", "start": 0.0, "stop": 1.0, "step": 0.05},
        )

    fine = threshold_candidates(
        np.array([0.1, 0.9]),
        {
            "method": "grid",
            "start": 0.0,
            "stop": 1.0,
            "step": 0.005,
            "max_step": 0.01,
        },
    )
    assert len(fine) == 201
    assert fine[1] == pytest.approx(0.005)


def test_nested_inference_is_paired_corrected_and_secondary_is_holm_adjusted():
    config = nested_test_config()
    rows = []
    for outer_fold in range(4):
        for role, cost, average_precision in [
            ("selected_procedure", 1.0 + outer_fold * 0.1, 0.7),
            ("primary_baseline", 1.8 + outer_fold * 0.1, 0.4),
        ]:
            rows.append(
                {
                    "outer_fold": outer_fold,
                    "evaluation_role": role,
                    "cost_per_sample": cost,
                    "average_precision": average_precision,
                    "outer_train_rows": 90,
                    "outer_test_rows": 30,
                }
            )

    inference = statistical_inference_rows(config, rows)

    assert inference[0]["metric"] == "cost_per_sample"
    assert inference[0]["inference_method"] == "corrected_resampled_t"
    assert inference[0]["multiplicity_method"] == "none_single_primary"
    assert inference[1]["multiplicity_method"] == "holm"
    assert inference[0]["dependence_correction"] > 1 / inference[0]["n_pairs"]


def _record_preprocessor_fits(monkeypatch):
    """Record the parameters learned by every LeakageSafePreprocessor fit."""
    fits = []
    original_fit_transform = LeakageSafePreprocessor.fit_transform

    def recording_fit_transform(self, X, y):
        result = original_fit_transform(self, X, y)
        fits.append(
            {
                "rows": len(X),
                "removed_all_null": list(self.removed_all_null_columns_),
                "removed_zero_variance": list(self.removed_zero_variance_columns_),
                "imputer_statistics": self.imputer.statistics_.copy(),
                "selected_features": list(self.feature_names_),
                "scaler_mean": self.scaler.mean_.copy(),
                "scaler_scale": self.scaler.scale_.copy(),
            }
        )
        return result

    monkeypatch.setattr(LeakageSafePreprocessor, "fit_transform", recording_fit_transform)
    return fits


def test_outer_test_feature_changes_cannot_change_locked_selection(monkeypatch):
    """A2: changing only outer-test features leaves selection and fitted preprocessing unchanged."""
    config = nested_test_config()
    X, y = synthetic_dataset()
    train_indices, test_indices = make_outer_splits(config, X, y)[0]
    candidates = build_candidates(config)

    changed_X = X.copy()
    changed_X.iloc[test_indices] = changed_X.iloc[test_indices] + 1000.0
    changed_X.iloc[test_indices[:5], changed_X.columns.get_loc("noise_1")] = np.nan
    pd.testing.assert_frame_equal(changed_X.iloc[train_indices], X.iloc[train_indices])

    fits = _record_preprocessor_fits(monkeypatch)
    original = evaluate_outer_fold(
        config, X, y, train_indices, test_indices, outer_fold=0, candidates=candidates
    )
    original_fits = list(fits)
    fits.clear()
    changed = evaluate_outer_fold(
        config, changed_X, y, train_indices, test_indices, outer_fold=0, candidates=candidates
    )
    changed_fits = list(fits)

    selection_columns = [
        "evaluation_role",
        "model_name",
        "imbalance_strategy",
        "feature_selection_k",
        "hyperparameters",
        "calibration",
        "selected_threshold",
    ]
    pd.testing.assert_frame_equal(
        pd.DataFrame(original["selections"])[selection_columns],
        pd.DataFrame(changed["selections"])[selection_columns],
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame(original["inner_trace"]),
        pd.DataFrame(changed["inner_trace"]),
    )
    assert len(original_fits) == len(changed_fits) > 0
    for before, after in zip(original_fits, changed_fits):
        assert before["rows"] == after["rows"]
        assert before["removed_all_null"] == after["removed_all_null"]
        assert before["removed_zero_variance"] == after["removed_zero_variance"]
        assert before["selected_features"] == after["selected_features"]
        for key in ["imputer_statistics", "scaler_mean", "scaler_scale"]:
            np.testing.assert_array_equal(before[key], after[key])
    # No preprocessing fit saw more rows than the outer training set.
    assert max(fit["rows"] for fit in original_fits) == len(train_indices)
    # The shifted test features did reach the scoring step.
    original_scores = [row["fail_score"] for row in original["predictions"]]
    changed_scores = [row["fail_score"] for row in changed["predictions"]]
    assert original_scores != changed_scores


def _narrow_calibration_scores():
    """Raw scores in a narrow band, like the window-1 random forest in the formal run."""
    rng = np.random.default_rng(12)
    scores = rng.uniform(0.05, 0.13, size=400)
    y = (rng.uniform(size=400) < (scores - 0.04) * 2.0).astype(int)
    return scores, y


def test_sigmoid_calibrator_is_unchanged_l2_logistic_regression():
    """E2 test 1: "sigmoid" still equals the original default-L2 logistic fit exactly."""
    scores, y = _narrow_calibration_scores()
    reference = LogisticRegression(solver="lbfgs", random_state=0).fit(scores.reshape(-1, 1), y)

    calibrator = ScoreCalibrator("sigmoid").fit(scores, y)

    np.testing.assert_array_equal(calibrator.model.coef_, reference.coef_)
    np.testing.assert_array_equal(calibrator.model.intercept_, reference.intercept_)
    np.testing.assert_array_equal(
        calibrator.transform(scores),
        reference.predict_proba(scores.reshape(-1, 1))[:, 1],
    )


def test_unpenalized_platt_calibrator_fits_without_shrinking_the_slope():
    """E2 test 2: platt_unpenalized fits, stays in [0, 1], and is not shrunk relative to sigmoid."""
    scores, y = _narrow_calibration_scores()

    sigmoid = ScoreCalibrator("sigmoid").fit(scores, y)
    unpenalized = ScoreCalibrator("platt_unpenalized").fit(scores, y)
    calibrated = unpenalized.transform(scores)

    assert unpenalized.model.penalty is None
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    assert abs(unpenalized.model.coef_[0, 0]) >= abs(sigmoid.model.coef_[0, 0])
    assert np.ptp(calibrated) > np.ptp(sigmoid.transform(scores))
