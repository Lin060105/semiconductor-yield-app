import pickle

import pandas as pd
import pytest

import utils


def test_load_feature_config_from_pickle(tmp_path):
    config = tmp_path / "required_features.pkl"
    with config.open("wb") as handle:
        pickle.dump(["feature_2", "feature_1"], handle)

    assert utils.load_feature_config(config_path=config, data_paths=()) == ["feature_2", "feature_1"]


def test_load_feature_config_falls_back_to_csv_header(tmp_path):
    data_path = tmp_path / "training.csv"
    pd.DataFrame(
        {
            "feature_1": [0.1],
            "feature_2": [0.2],
            "label": [1],
            "timestamp": ["2026-01-01"],
        }
    ).to_csv(data_path, index=False)

    features = utils.load_feature_config(config_path=tmp_path / "missing.pkl", data_paths=(data_path,))

    assert features == ["feature_1", "feature_2"]


def test_prepare_features_drops_targets_reorders_and_coerces_numeric():
    data = pd.DataFrame(
        {
            "feature_2": ["2.5"],
            "label": [1],
            "extra": ["ignored"],
            "feature_1": ["1.5"],
        }
    )

    prepared = utils.prepare_features(data, ["feature_1", "feature_2"])

    assert list(prepared.columns) == ["feature_1", "feature_2"]
    assert prepared.iloc[0].tolist() == [1.5, 2.5]


def test_prepare_features_reports_missing_columns():
    data = pd.DataFrame({"feature_1": [1.0]})

    with pytest.raises(ValueError, match="Missing required columns: feature_2"):
        utils.prepare_features(data, ["feature_1", "feature_2"])


def test_apply_decision_threshold_infers_fail_probability_from_pycaret_score():
    predictions = pd.DataFrame(
        {
            "prediction_label": [0, 1],
            "prediction_score": [0.80, 0.70],
        }
    )

    result = utils.apply_decision_threshold(predictions, threshold=0.50)

    assert result["fail_probability"].round(2).tolist() == [0.20, 0.70]
    assert result["prediction_label_thresholded"].tolist() == [0, 1]


def test_apply_decision_threshold_supports_old_pycaret_column_names():
    predictions = pd.DataFrame({"Label": [0], "Score": [0.65]})

    result = utils.apply_decision_threshold(predictions, threshold=0.30)

    assert result.loc[0, "prediction_label"] == 0
    assert result.loc[0, "fail_probability"] == pytest.approx(0.35)
    assert result.loc[0, "prediction_label_thresholded"] == 1
