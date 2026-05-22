from pathlib import Path
import pickle

import numpy as np
import pandas as pd

try:
    import streamlit as st
except Exception:  # pragma: no cover - streamlit is optional for unit tests
    st = None


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_FEATURE_CONFIG = REPO_ROOT / "required_features.pkl"
DEFAULT_TRAINING_DATA_PATHS = (
    REPO_ROOT / "data" / "secom_processed.csv",
    REPO_ROOT / "secom_processed.csv",
    REPO_ROOT / "reports" / "secom_processed.csv",
)
TARGET_COLUMNS = ("label", "timestamp")


def _cache_resource(func):
    if st is None:
        return func
    return st.cache_resource(func)


def _show_error(message):
    if st is not None:
        st.error(message)


def _load_pycaret_predictor():
    from pycaret.classification import predict_model

    return predict_model


def _load_pycaret_model_loader():
    from pycaret.classification import load_model

    return load_model


@_cache_resource
def load_model_cached(model_path):
    """Load a PyCaret model while keeping PyCaret as an optional import."""
    path = Path(model_path)
    pkl_path = path if path.suffix == ".pkl" else path.with_suffix(".pkl")
    if not pkl_path.exists():
        _show_error(f"找不到模型檔案: {pkl_path}")
        return None

    try:
        load_model = _load_pycaret_model_loader()
        return load_model(str(path.with_suffix("")))
    except Exception as exc:
        _show_error(f"無法載入模型: {exc}")
        return None


def load_feature_config(config_path=DEFAULT_FEATURE_CONFIG, data_paths=DEFAULT_TRAINING_DATA_PATHS):
    """Load the canonical feature order from pickle, falling back to training CSV headers."""
    config_path = Path(config_path)
    if config_path.exists():
        with config_path.open("rb") as handle:
            features = pickle.load(handle)
        return list(features)

    for data_path in data_paths:
        data_path = Path(data_path)
        if data_path.exists():
            header = pd.read_csv(data_path, nrows=0)
            return [column for column in header.columns if column not in TARGET_COLUMNS]

    return []


def prepare_features(data, required_features, target_columns=TARGET_COLUMNS):
    """
    Validate, clean, and reorder uploaded data for model inference.

    Extra columns are ignored, target columns are removed, and required columns are
    returned in the exact order used during training.
    """
    if not required_features:
        raise ValueError("Feature configuration is empty; run training or provide required_features.pkl.")

    frame = data.copy()
    frame = frame.drop(columns=[column for column in target_columns if column in frame.columns])

    missing = [column for column in required_features if column not in frame.columns]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "..." if len(missing) > 10 else ""
        raise ValueError(f"Missing required columns: {preview}{suffix}")

    prepared = frame.loc[:, required_features].copy()
    return prepared.apply(pd.to_numeric, errors="coerce")


def normalize_prediction_columns(predictions):
    """Normalize PyCaret 2/3 prediction output names to prediction_label/score."""
    rename_map = {}
    if "Label" in predictions.columns and "prediction_label" not in predictions.columns:
        rename_map["Label"] = "prediction_label"
    if "Score" in predictions.columns and "prediction_score" not in predictions.columns:
        rename_map["Score"] = "prediction_score"
    return predictions.rename(columns=rename_map).copy()


def infer_fail_probability(predictions):
    """
    Return the probability-like score for class 1 (Fail).

    PyCaret commonly returns `prediction_score` as confidence in the predicted
    class, so for predicted Pass rows we invert the score.
    """
    predictions = normalize_prediction_columns(predictions)
    fail_score_candidates = (
        "prediction_score_1",
        "prediction_probability_1",
        "Score_1",
        "probability_1",
    )
    for column in fail_score_candidates:
        if column in predictions.columns:
            return pd.to_numeric(predictions[column], errors="coerce").clip(0, 1)

    if {"prediction_label", "prediction_score"}.issubset(predictions.columns):
        labels = pd.to_numeric(predictions["prediction_label"], errors="coerce")
        scores = pd.to_numeric(predictions["prediction_score"], errors="coerce").clip(0, 1)
        return pd.Series(np.where(labels == 1, scores, 1 - scores), index=predictions.index)

    raise ValueError("Prediction output must include prediction_label and prediction_score.")


def apply_decision_threshold(predictions, threshold):
    """Add fail_probability and thresholded label columns to prediction results."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    normalized = normalize_prediction_columns(predictions)
    fail_probability = infer_fail_probability(normalized)
    normalized["fail_probability"] = fail_probability
    normalized["decision_threshold"] = threshold
    normalized["prediction_label_thresholded"] = (fail_probability >= threshold).astype(int)
    return normalized


def make_prediction(model, input_data, required_features=None, threshold=0.5):
    """Run one prediction and return the thresholded label plus fail probability."""
    predict_model = _load_pycaret_predictor()
    input_df = pd.DataFrame([input_data])
    if required_features is not None:
        input_df = prepare_features(input_df, required_features)

    predictions = predict_model(model, data=input_df)
    predictions = apply_decision_threshold(predictions, threshold)
    row = predictions.iloc[0]
    return int(row["prediction_label_thresholded"]), float(row["fail_probability"])


def make_batch_prediction(model, data, required_features=None, threshold=0.5):
    """Run batch prediction on a DataFrame or uploaded CSV-like object."""
    predict_model = _load_pycaret_predictor()
    frame = pd.read_csv(data) if not isinstance(data, pd.DataFrame) else data.copy()
    if required_features is not None:
        frame = prepare_features(frame, required_features)

    predictions = predict_model(model, data=frame)
    return apply_decision_threshold(predictions, threshold)
