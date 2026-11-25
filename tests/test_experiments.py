import numpy as np
import pandas as pd
import pytest

from experiments.data_pipeline import (
    LeakageSafePreprocessor,
    load_dataset,
    load_raw_secom_dataset,
    make_stratified_split,
)
from experiments.metrics import (
    brier_score,
    calibration_bins,
    calibration_metrics,
    evaluate_selected_threshold_on_test,
    ranking_metrics,
    score_at_threshold,
    select_threshold_on_validation,
    threshold_values,
)
from experiments.modeling import make_model
from experiments.research_runner import configured_cost_ratios, ratio_label, write_cost_sensitivity_outputs
from experiments.research_runner import sigmoid_calibrated_scores


def test_raw_secom_loader_preserves_missing_values_before_split():
    X, y = load_raw_secom_dataset("data/secom_features.txt", "data/secom_labels.txt")

    assert X.shape == (1567, 590)
    assert len(y) == 1567
    assert int(y.sum()) == 104
    assert X.isna().sum().sum() > 0


def test_stratified_split_preserves_expected_sizes_and_fail_counts():
    X, y = load_dataset("data/secom_processed.csv")

    split = make_stratified_split(X, y, seed=7)

    assert len(split.y_train) == 939
    assert len(split.y_val) == 314
    assert len(split.y_test) == 314
    assert int(split.y_train.sum()) == 62
    assert int(split.y_val.sum()) == 21
    assert int(split.y_test.sum()) == 21


def test_stratified_split_consumes_configured_holdout_fractions():
    X = pd.DataFrame({"feature": np.arange(200)})
    y = pd.Series([0, 1] * 100)
    configured = {
        "train_fraction": 0.50,
        "validation_fraction": 0.25,
        "test_fraction": 0.25,
    }

    split = make_stratified_split(X, y, seed=7, split_config=configured)

    assert len(split.y_train) == 100
    assert len(split.y_val) == 50
    assert len(split.y_test) == 50


def test_stratified_split_rejects_fractions_that_do_not_sum_to_one():
    X = pd.DataFrame({"feature": np.arange(100)})
    y = pd.Series([0, 1] * 50)

    with pytest.raises(ValueError, match="sum to 1.0"):
        make_stratified_split(
            X,
            y,
            seed=7,
            split_config={
                "train_fraction": 0.70,
                "validation_fraction": 0.20,
                "test_fraction": 0.20,
            },
        )


def test_preprocessor_fits_imputer_selector_and_scaler_on_train_only():
    X_train = pd.DataFrame(
        {
            "feature_1": [1.0, 2.0, np.nan, 4.0],
            "feature_2": [7.0, 7.0, 7.0, 7.0],
            "feature_3": [0.0, 1.0, 0.0, 1.0],
            "feature_4": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    y_train = pd.Series([0, 1, 0, 1])
    X_val = pd.DataFrame(
        {
            "feature_1": [999.0, np.nan],
            "feature_2": [1.0, 2.0],
            "feature_3": [999.0, 999.0],
            "feature_4": [1.0, 2.0],
        }
    )
    preprocessor = LeakageSafePreprocessor(feature_selection_k="all")

    transformed_train = preprocessor.fit_transform(X_train, y_train)
    transformed_val = preprocessor.transform(X_val)

    assert preprocessor.keep_columns_ == ["feature_1", "feature_3"]
    assert preprocessor.removed_zero_variance_columns_ == ["feature_2"]
    assert preprocessor.removed_all_null_columns_ == ["feature_4"]
    assert preprocessor.imputer.statistics_.tolist() == pytest.approx([2.0, 0.5])
    assert transformed_train.shape == (4, 2)
    assert transformed_val.shape == (2, 2)


def test_threshold_values_include_configured_endpoints():
    thresholds = threshold_values({"start": 0.05, "stop": 0.95, "step": 0.05})

    assert thresholds[0] == 0.05
    assert thresholds[-1] == 0.95
    assert len(thresholds) == 19


def test_cost_sensitive_score_uses_industrial_fn_fp_matrix():
    y_true = np.array([1, 1, 0, 0])
    scores = np.array([0.90, 0.20, 0.80, 0.10])

    result = score_at_threshold(y_true, scores, threshold=0.50, fn_cost=100, fp_cost=5)

    assert result["tp"] == 1
    assert result["fn"] == 1
    assert result["fp"] == 1
    assert result["tn"] == 1
    assert result["cost_score"] == 105
    assert result["false_negative_rate"] == 0.5
    assert "average_precision" in result
    assert "pr_auc" in result
    assert result["average_precision"] != pytest.approx(result["pr_auc"])


def test_threshold_selection_uses_validation_not_test_scores():
    thresholds = np.array([0.25, 0.75])
    y_val = np.array([1, 1, 0, 0])
    val_scores = np.array([0.80, 0.30, 0.70, 0.10])
    y_test = np.array([1, 1, 0, 0])
    test_scores = np.array([0.90, 0.80, 0.70, 0.60])

    selected, _ = select_threshold_on_validation(y_val, val_scores, thresholds, fn_cost=100, fp_cost=5)
    test_result = evaluate_selected_threshold_on_test(
        y_test,
        test_scores,
        selected["threshold"],
        fn_cost=100,
        fp_cost=5,
    )

    assert selected["threshold"] == 0.25
    assert test_result["threshold"] == 0.25
    assert test_result["fp"] == 2


def test_ranking_metrics_report_required_top_k_recalls():
    y_true = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    scores = np.array([0.99, 0.97, 0.10, 0.20, 0.30, 0.98, 0.40, 0.50, 0.60, 0.70])

    result = ranking_metrics(y_true, scores)

    assert set(result) == {
        "recall_at_top_5_percent",
        "recall_at_top_10_percent",
        "recall_at_top_20_percent",
    }
    assert result["recall_at_top_5_percent"] == pytest.approx(1 / 3)
    assert result["recall_at_top_10_percent"] == pytest.approx(1 / 3)
    assert result["recall_at_top_20_percent"] == pytest.approx(2 / 3)


def test_cost_sensitivity_output_contains_configured_ratios(tmp_path):
    config = {
        "experiment": {
            "cost_ratios": [
                {"false_negative": 100, "false_positive": 5},
                {"false_negative": 50, "false_positive": 5},
                {"false_negative": 20, "false_positive": 5},
                {"false_negative": 10, "false_positive": 5},
                {"false_negative": 5, "false_positive": 5},
            ]
        }
    }
    rows = []
    for fn_cost, fp_cost in configured_cost_ratios(config):
        rows.append(
            {
                "cost_ratio": ratio_label(fn_cost, fp_cost),
                "fn_cost": fn_cost,
                "fp_cost": fp_cost,
                "model_name": "random_forest",
                "sampling_method": "class_weight",
                "selected_threshold": 0.1,
                "recall": 1.0,
                "precision": 0.5,
                "f2_score": 0.8,
                "roc_auc": 0.7,
                "pr_auc": 0.2,
                "false_negative_rate": 0.0,
                "cost_score": 10,
            }
        )

    write_cost_sensitivity_outputs(rows, tmp_path)
    output = pd.read_csv(tmp_path / "cost_sensitivity.csv")

    assert set(output["cost_ratio"]) == {"100:5", "50:5", "20:5", "10:5", "5:5"}
    assert {"cost_score_mean", "selected_threshold_mean", "is_best_for_cost_ratio"}.issubset(output.columns)


def test_calibration_metrics_return_brier_and_bins():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    bins = calibration_bins(y_true, scores, n_bins=5)
    metrics = calibration_metrics(y_true, scores, baseline_prevalence=0.5)

    assert brier_score(y_true, scores) == pytest.approx(0.025)
    assert len(bins) == 5
    assert {"bin", "count", "mean_predicted_probability", "observed_fail_rate"}.issubset(bins[0])
    assert metrics["brier_skill_score"] > 0.0
    assert metrics["log_loss"] < metrics["prevalence_baseline_log_loss"]
    assert np.isfinite(metrics["calibration_intercept"])
    assert np.isfinite(metrics["calibration_slope"])


def test_isolation_forest_detector_supports_sigmoid_calibration():
    rng = np.random.default_rng(123)
    X_train = pd.DataFrame(rng.normal(size=(40, 4)), columns=[f"feature_{index}" for index in range(4)])
    X_val = pd.DataFrame(rng.normal(size=(20, 4)), columns=X_train.columns)
    X_test = pd.DataFrame(rng.normal(size=(10, 4)), columns=X_train.columns)
    y_train = pd.Series([0, 1] * 20)
    y_val = pd.Series([0, 1] * 10)

    model = make_model("isolation_forest", seed=123, y_train=y_train, n_jobs=1)
    model.fit(X_train, y_train)

    calibrated_scores = sigmoid_calibrated_scores(model, X_val, y_val, X_test)

    assert calibrated_scores.shape == (10,)
    assert np.all((calibrated_scores >= 0.0) & (calibrated_scores <= 1.0))
