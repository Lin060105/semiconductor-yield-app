import pandas as pd

import utils


def test_make_batch_prediction_prepares_features_and_applies_threshold(monkeypatch):
    captured = {}

    def fake_predict_model(model, data):
        captured["model"] = model
        captured["columns"] = list(data.columns)
        return pd.DataFrame(
            {
                "prediction_label": [0, 1],
                "prediction_score": [0.90, 0.60],
            }
        )

    monkeypatch.setattr(utils, "_load_pycaret_predictor", lambda: fake_predict_model)

    input_data = pd.DataFrame(
        {
            "feature_2": [2.0, 3.0],
            "label": [0, 1],
            "feature_1": [1.0, 4.0],
            "extra": [99, 100],
        }
    )

    result = utils.make_batch_prediction(
        model="fake-model",
        data=input_data,
        required_features=["feature_1", "feature_2"],
        threshold=0.50,
    )

    assert captured == {"model": "fake-model", "columns": ["feature_1", "feature_2"]}
    assert result["fail_probability"].round(2).tolist() == [0.10, 0.60]
    assert result["prediction_label_thresholded"].tolist() == [0, 1]


def test_make_prediction_returns_thresholded_label_and_fail_probability(monkeypatch):
    def fake_predict_model(model, data):
        return pd.DataFrame({"prediction_label": [0], "prediction_score": [0.65]})

    monkeypatch.setattr(utils, "_load_pycaret_predictor", lambda: fake_predict_model)

    label, score = utils.make_prediction(
        model="fake-model",
        input_data={"feature_1": 1, "feature_2": 2},
        required_features=["feature_1", "feature_2"],
        threshold=0.30,
    )

    assert label == 1
    assert score == 0.35
