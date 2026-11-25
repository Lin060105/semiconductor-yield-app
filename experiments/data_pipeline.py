from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from experiments.data_integrity import verify_raw_data_from_config


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names: list
    split_counts: dict
    preprocessor: object


class LeakageSafePreprocessor:
    def __init__(self, feature_selection_k=80):
        self.feature_selection_k = feature_selection_k
        self.imputer = SimpleImputer(strategy="median")
        self.selector = None
        self.scaler = StandardScaler()
        self.feature_names_ = None
        self.keep_columns_ = None
        self.removed_all_null_columns_ = []
        self.removed_zero_variance_columns_ = []

    def _should_select_features(self, n_features):
        if self.feature_selection_k is None:
            return False
        if isinstance(self.feature_selection_k, str) and self.feature_selection_k.lower() == "all":
            return False
        return int(self.feature_selection_k) < n_features

    def _fit_filter_columns(self, X):
        all_null = X.columns[X.isna().all(axis=0)].tolist()
        remaining = X.drop(columns=all_null)
        zero_variance = remaining.columns[remaining.nunique(dropna=True) <= 1].tolist()
        self.removed_all_null_columns_ = all_null
        self.removed_zero_variance_columns_ = zero_variance
        self.keep_columns_ = [column for column in X.columns if column not in set(all_null + zero_variance)]

    def _filter_columns(self, X):
        missing = [column for column in self.keep_columns_ if column not in X.columns]
        if missing:
            preview = ", ".join(missing[:10])
            raise ValueError(f"Missing columns during preprocessing transform: {preview}")
        return X.loc[:, self.keep_columns_]

    def fit_transform(self, X, y):
        self._fit_filter_columns(X)
        X_filtered = self._filter_columns(X)
        X_imp = self.imputer.fit_transform(X_filtered)
        feature_names = np.array(X_filtered.columns)

        if self._should_select_features(X_imp.shape[1]):
            k = min(int(self.feature_selection_k), X_imp.shape[1])
            self.selector = SelectKBest(score_func=f_classif, k=k)
            X_sel = self.selector.fit_transform(X_imp, y)
            feature_names = feature_names[self.selector.get_support()]
        else:
            self.selector = None
            X_sel = X_imp

        X_scaled = self.scaler.fit_transform(X_sel)
        self.feature_names_ = feature_names.tolist()
        return pd.DataFrame(X_scaled, columns=self.feature_names_, index=X.index)

    def transform(self, X):
        X_filtered = self._filter_columns(X)
        X_imp = self.imputer.transform(X_filtered)
        X_sel = self.selector.transform(X_imp) if self.selector is not None else X_imp
        X_scaled = self.scaler.transform(X_sel)
        return pd.DataFrame(X_scaled, columns=self.feature_names_, index=X.index)


def load_raw_secom_dataset(
    features_path,
    labels_path,
    expected_feature_count=590,
    include_timestamps=False,
):
    features_path = Path(features_path)
    labels_path = Path(labels_path)
    if not features_path.exists():
        raise FileNotFoundError(f"Raw feature file not found: {features_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Raw label file not found: {labels_path}")

    feature_names = [f"feature_{index + 1}" for index in range(expected_feature_count)]
    X = pd.read_csv(features_path, sep=r"\s+", header=None, names=feature_names)
    labels = pd.read_csv(labels_path, sep=r"\s+", header=None, names=["label", "timestamp"])
    if len(X) != len(labels):
        raise ValueError("Raw feature and label files contain different row counts.")

    timestamps = pd.to_datetime(
        labels["timestamp"],
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    ).rename("timestamp")
    y = labels["label"].replace({-1: 0, 1: 1}).astype(int)
    X = X.apply(pd.to_numeric, errors="coerce")
    if include_timestamps:
        return X, y, timestamps
    return X, y


def load_processed_dataset(data_path, target_column="label"):
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    frame = pd.read_csv(data_path)
    if target_column not in frame.columns:
        raise ValueError(f"Target column not found: {target_column}")

    y = frame[target_column].astype(int)
    X = frame.drop(columns=[target_column])
    if "timestamp" in X.columns:
        X = X.drop(columns=["timestamp"])
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y


def load_dataset(data_path, target_column="label"):
    return load_processed_dataset(data_path, target_column=target_column)


def load_dataset_from_config(data_config, repo_root, include_timestamps=False):
    source = data_config.get("source", "processed_csv")
    if source == "raw_secom":
        verify_raw_data_from_config(data_config, repo_root)
        return load_raw_secom_dataset(
            Path(repo_root) / data_config["raw_features_path"],
            Path(repo_root) / data_config["raw_labels_path"],
            expected_feature_count=int(data_config.get("expected_feature_count", 590)),
            include_timestamps=include_timestamps,
        )
    if include_timestamps:
        raise ValueError("Temporal evaluation requires raw_secom timestamp data.")
    return load_processed_dataset(
        Path(repo_root) / data_config.get("path", data_config.get("processed_path")),
        target_column=data_config.get("target_column", "label"),
    )


def _validated_holdout_fractions(split_config=None):
    split_config = split_config or {}
    fractions = {
        "train": float(split_config.get("train_fraction", 0.60)),
        "validation": float(split_config.get("validation_fraction", 0.20)),
        "test": float(split_config.get("test_fraction", 0.20)),
    }
    if any(value <= 0.0 or value >= 1.0 for value in fractions.values()):
        raise ValueError("Train, validation, and test fractions must each be between 0 and 1.")
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("Train, validation, and test fractions must sum to 1.0.")
    return fractions


def make_stratified_split(X, y, seed, split_config=None):
    fractions = _validated_holdout_fractions(split_config)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=fractions["test"],
        random_state=seed,
        stratify=y,
    )
    validation_within_train_val = fractions["validation"] / (
        fractions["train"] + fractions["validation"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_within_train_val,
        random_state=seed,
        stratify=y_train_val,
    )
    return SplitData(X_train, X_val, X_test, y_train, y_val, y_test)


def prepare_seed_data(
    data_path,
    target_column,
    seed,
    feature_selection_k,
    split_config=None,
):
    X, y = load_dataset(data_path, target_column=target_column)
    return prepare_seed_data_from_frame(
        X,
        y,
        seed,
        feature_selection_k,
        split_config=split_config,
    )


def prepare_seed_data_from_config(
    data_config,
    repo_root,
    seed,
    feature_selection_k,
    split_config=None,
):
    X, y = load_dataset_from_config(data_config, repo_root)
    return prepare_seed_data_from_frame(
        X,
        y,
        seed,
        feature_selection_k,
        split_config=split_config,
    )


def prepare_seed_data_from_frame(
    X,
    y,
    seed,
    feature_selection_k,
    split_config=None,
):
    fractions = _validated_holdout_fractions(split_config)
    split = make_stratified_split(X, y, seed, split_config=split_config)
    preprocessor = LeakageSafePreprocessor(feature_selection_k=feature_selection_k)

    X_train = preprocessor.fit_transform(split.X_train, split.y_train)
    X_val = preprocessor.transform(split.X_val)
    X_test = preprocessor.transform(split.X_test)

    split_counts = {
        "seed": seed,
        "configured_train_fraction": fractions["train"],
        "configured_validation_fraction": fractions["validation"],
        "configured_test_fraction": fractions["test"],
        "train_rows": len(split.y_train),
        "val_rows": len(split.y_val),
        "test_rows": len(split.y_test),
        "train_fail": int(split.y_train.sum()),
        "val_fail": int(split.y_val.sum()),
        "test_fail": int(split.y_test.sum()),
        "features_before_filtering": int(split.X_train.shape[1]),
        "removed_all_null_features": len(preprocessor.removed_all_null_columns_),
        "removed_zero_variance_features": len(preprocessor.removed_zero_variance_columns_),
        "features_after_selection": len(preprocessor.feature_names_),
    }

    return PreparedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=split.y_train.reset_index(drop=True),
        y_val=split.y_val.reset_index(drop=True),
        y_test=split.y_test.reset_index(drop=True),
        feature_names=preprocessor.feature_names_,
        split_counts=split_counts,
        preprocessor=preprocessor,
    )
