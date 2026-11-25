"""A3: every learned preprocessing parameter depends only on the training rows.

Each test fits once on the original data and once after overwriting every
non-training row with extreme values that would move each learned parameter
if it leaked into the fit: all-null filtering, zero-variance filtering, median
imputation, ANOVA F feature selection, and standard scaling.
"""
import numpy as np
import pandas as pd

from experiments.data_pipeline import (
    LeakageSafePreprocessor,
    make_stratified_split,
    prepare_seed_data_from_frame,
)


def preprocessing_dataset():
    rng = np.random.default_rng(31)
    y = pd.Series([0] * 80 + [1] * 20)
    X = pd.DataFrame(
        {
            "signal": y + rng.normal(scale=0.5, size=len(y)),
            "noise": rng.normal(size=len(y)),
            "partly_missing": rng.normal(size=len(y)),
            "always_missing": np.nan,
            "constant": 3.0,
            "weak": rng.normal(scale=0.1, size=len(y)) + 0.05 * y,
        }
    )
    X.loc[::7, "partly_missing"] = np.nan
    return X, y


def extreme_outside(X, keep_index):
    """Overwrite every row outside ``keep_index`` with values that would move any fit."""
    changed = X.copy()
    outside = changed.index.difference(keep_index)
    changed.loc[outside, "signal"] = 1.0e6
    changed.loc[outside, "noise"] = -1.0e6
    changed.loc[outside, "partly_missing"] = np.nan  # would shift the median
    changed.loc[outside, "always_missing"] = 5.0  # would rescue the all-null column
    changed.loc[outside, "constant"] = np.arange(len(outside), dtype=float)  # would break zero variance
    changed.loc[outside, "weak"] = 1.0e3  # would change the F score ranking
    return changed


def learned_parameters(preprocessor):
    return {
        "removed_all_null": list(preprocessor.removed_all_null_columns_),
        "removed_zero_variance": list(preprocessor.removed_zero_variance_columns_),
        "keep_columns": list(preprocessor.keep_columns_),
        "imputer_statistics": preprocessor.imputer.statistics_.copy(),
        "selector_scores": (
            None if preprocessor.selector is None else preprocessor.selector.scores_.copy()
        ),
        "selected_features": list(preprocessor.feature_names_),
        "scaler_mean": preprocessor.scaler.mean_.copy(),
        "scaler_scale": preprocessor.scaler.scale_.copy(),
    }


def assert_same_parameters(before, after):
    for key in ["removed_all_null", "removed_zero_variance", "keep_columns", "selected_features"]:
        assert before[key] == after[key], key
    for key in ["imputer_statistics", "scaler_mean", "scaler_scale"]:
        np.testing.assert_array_equal(before[key], after[key], err_msg=key)
    if before["selector_scores"] is None:
        assert after["selector_scores"] is None
    else:
        np.testing.assert_array_equal(before["selector_scores"], after["selector_scores"])


def test_holdout_preprocessing_learns_only_from_training_rows():
    X, y = preprocessing_dataset()
    split = make_stratified_split(X, y, seed=4)
    changed_X = extreme_outside(X, split.X_train.index)
    # The split depends only on y and the seed, so the training rows are untouched.
    pd.testing.assert_frame_equal(changed_X.loc[split.X_train.index], split.X_train)

    original = prepare_seed_data_from_frame(X, y, seed=4, feature_selection_k=2)
    changed = prepare_seed_data_from_frame(changed_X, y, seed=4, feature_selection_k=2)

    before = learned_parameters(original.preprocessor)
    after = learned_parameters(changed.preprocessor)
    assert before["removed_all_null"] == ["always_missing"]
    assert before["removed_zero_variance"] == ["constant"]
    assert before["selector_scores"] is not None
    assert_same_parameters(before, after)
    pd.testing.assert_frame_equal(original.X_train, changed.X_train)
    # The extreme rows did reach the transform step for validation and test.
    assert not original.X_test.equals(changed.X_test)


def test_preprocessor_without_feature_selection_ignores_rows_it_is_not_given():
    X, y = preprocessing_dataset()
    train_index = X.index[:60]
    changed_X = extreme_outside(X, train_index)

    before = LeakageSafePreprocessor(feature_selection_k="all")
    before.fit_transform(X.loc[train_index], y.loc[train_index])
    after = LeakageSafePreprocessor(feature_selection_k="all")
    after.fit_transform(changed_X.loc[train_index], y.loc[train_index])

    assert before.selector is None
    assert_same_parameters(learned_parameters(before), learned_parameters(after))
