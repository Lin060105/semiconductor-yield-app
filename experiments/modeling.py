import importlib

import numpy as np
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class IsolationForestFailDetector(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state=0, contamination=0.07, n_estimators=120, n_jobs=-1):
        self.random_state = random_state
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X)
        train_scores = -self.model_.decision_function(X)
        self.min_score_ = float(np.min(train_scores))
        self.max_score_ = float(np.max(train_scores))
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict_proba(self, X):
        raw_scores = -self.model_.decision_function(X)
        denom = self.max_score_ - self.min_score_
        if denom <= 1e-12:
            fail_scores = np.zeros_like(raw_scores, dtype=float)
        else:
            fail_scores = (raw_scores - self.min_score_) / denom
        fail_scores = np.clip(fail_scores, 0.0, 1.0)
        return np.column_stack([1.0 - fail_scores, fail_scores])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def optional_import(module_name, package_name):
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        raise ImportError(f"{package_name} is not available: {exc}") from exc


def class_ratio(y):
    y = np.asarray(y)
    positives = max(1, int(y.sum()))
    negatives = max(1, int(len(y) - y.sum()))
    return negatives / positives


def make_model(
    model_name,
    seed,
    class_weight_mode=False,
    y_train=None,
    n_jobs=-1,
    hyperparameters=None,
):
    hyperparameters = dict(hyperparameters or {})
    class_weight = "balanced" if class_weight_mode else None

    if model_name == "logistic_regression":
        params = dict(
            C=1.0,
            class_weight=class_weight,
            max_iter=1000,
            random_state=seed,
            solver="liblinear",
        )
        params.update(hyperparameters)
        return LogisticRegression(**params)
    if model_name == "random_forest":
        params = dict(
            class_weight=class_weight,
            max_depth=10,
            min_samples_leaf=2,
            n_estimators=120,
            n_jobs=n_jobs,
            random_state=seed,
        )
        params.update(hyperparameters)
        return RandomForestClassifier(**params)
    if model_name == "balanced_random_forest":
        params = dict(
            max_depth=10,
            min_samples_leaf=2,
            n_estimators=120,
            n_jobs=n_jobs,
            random_state=seed,
        )
        params.update(hyperparameters)
        return BalancedRandomForestClassifier(**params)
    if model_name == "easy_ensemble":
        params = dict(
            n_estimators=10,
            n_jobs=n_jobs,
            random_state=seed,
        )
        params.update(hyperparameters)
        return EasyEnsembleClassifier(**params)
    if model_name == "isolation_forest":
        contamination = float(np.mean(y_train)) if y_train is not None else 0.07
        contamination = min(max(contamination, 0.01), 0.49)
        params = dict(
            contamination=contamination,
            n_estimators=120,
            n_jobs=n_jobs,
            random_state=seed,
        )
        params.update(hyperparameters)
        return IsolationForestFailDetector(**params)
    if model_name == "xgboost":
        xgb = optional_import("xgboost", "XGBoost")
        kwargs = {}
        if class_weight_mode and y_train is not None:
            kwargs["scale_pos_weight"] = class_ratio(y_train)
        params = dict(
            colsample_bytree=0.9,
            eval_metric="logloss",
            learning_rate=0.08,
            max_depth=3,
            n_estimators=120,
            n_jobs=max(1, n_jobs if n_jobs != -1 else 2),
            random_state=seed,
            subsample=0.9,
            verbosity=0,
            **kwargs,
        )
        params.update(hyperparameters)
        return xgb.XGBClassifier(**params)
    if model_name == "lightgbm":
        lgb = optional_import("lightgbm", "LightGBM")
        params = dict(
            class_weight=class_weight,
            learning_rate=0.05,
            max_depth=-1,
            n_estimators=120,
            n_jobs=n_jobs,
            num_leaves=31,
            random_state=seed,
            verbose=-1,
        )
        params.update(hyperparameters)
        return lgb.LGBMClassifier(**params)
    if model_name == "catboost":
        catboost = optional_import("catboost", "CatBoost")
        kwargs = {}
        if class_weight_mode:
            kwargs["auto_class_weights"] = "Balanced"
        params = dict(
            allow_writing_files=False,
            depth=4,
            iterations=120,
            learning_rate=0.08,
            random_seed=seed,
            verbose=False,
            **kwargs,
        )
        params.update(hyperparameters)
        return catboost.CatBoostClassifier(**params)

    raise ValueError(f"Unknown model: {model_name}")


def apply_resampling(X_train, y_train, sampling_method, seed):
    if sampling_method in ("no_resampling", "class_weight"):
        return X_train, y_train
    if sampling_method == "smote":
        return SMOTE(random_state=seed, k_neighbors=5).fit_resample(X_train, y_train)
    if sampling_method == "adasyn":
        return ADASYN(random_state=seed, n_neighbors=5).fit_resample(X_train, y_train)
    raise ValueError(f"Unknown sampling method: {sampling_method}")


def predict_fail_scores(model, X):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        return np.asarray(probabilities)[:, 1]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X))
        raw_min = raw.min()
        raw_max = raw.max()
        if raw_max - raw_min <= 1e-12:
            return np.zeros_like(raw, dtype=float)
        return (raw - raw_min) / (raw_max - raw_min)
    predictions = np.asarray(model.predict(X))
    return predictions.astype(float)
