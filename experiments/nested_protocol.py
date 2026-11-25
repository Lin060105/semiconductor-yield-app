import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from experiments.data_pipeline import LeakageSafePreprocessor, load_dataset_from_config
from experiments.metrics import (
    calibration_metrics,
    ranking_metrics,
    score_at_threshold,
    threshold_candidates,
)
from experiments.modeling import apply_resampling, make_model, predict_fail_scores
from experiments.reproducibility import start_run
from experiments.statistical_inference import (
    apply_endpoint_multiplicity,
    corrected_resampled_paired_inference,
    endpoint_lookup,
    endpoint_specs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"
REQUIRED_OUTPUTS = [
    "inner_selection_trace.csv",
    "outer_fold_selections.csv",
    "outer_test_predictions.csv",
    "outer_test_metrics.csv",
    "aggregate_metrics.csv",
    "statistical_inference.csv",
]


@dataclass(frozen=True)
class Candidate:
    model_name: str
    imbalance_strategy: str
    feature_selection_k: object
    hyperparameters_json: str
    calibration: str

    @property
    def hyperparameters(self):
        return json.loads(self.hyperparameters_json)

    @property
    def candidate_id(self):
        return "|".join(
            [
                self.model_name,
                self.imbalance_strategy,
                str(self.feature_selection_k),
                self.calibration,
                self.hyperparameters_json,
            ]
        )

    def as_dict(self):
        return {
            "candidate_id": self.candidate_id,
            "model_name": self.model_name,
            "imbalance_strategy": self.imbalance_strategy,
            "feature_selection_k": self.feature_selection_k,
            "hyperparameters": self.hyperparameters_json,
            "calibration": self.calibration,
        }


class ScoreCalibrator:
    def __init__(self, method):
        self.method = method
        self.model = None

    def fit(self, scores, y):
        scores = np.asarray(scores, dtype=float)
        y = np.asarray(y, dtype=int)
        if np.unique(y).size != 2:
            raise ValueError("Calibration holdout must contain both classes.")
        if self.method == "sigmoid":
            self.model = LogisticRegression(solver="lbfgs", random_state=0)
            self.model.fit(scores.reshape(-1, 1), y)
        elif self.method == "platt_unpenalized":
            # Exploratory option (docs/exploratory_analysis_plan.md, E2). "sigmoid"
            # above keeps scikit-learn's default L2 penalty (C=1.0), which shrinks
            # the slope when raw scores span a narrow range; this variant removes
            # the penalty and leaves everything else the same.
            self.model = LogisticRegression(penalty=None, solver="lbfgs")
            self.model.fit(scores.reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip")
            self.model.fit(scores, y)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def transform(self, scores):
        scores = np.asarray(scores, dtype=float)
        if self.method in {"sigmoid", "platt_unpenalized"}:
            return self.model.predict_proba(scores.reshape(-1, 1))[:, 1]
        return np.asarray(self.model.predict(scores), dtype=float)


@dataclass
class FittedCandidate:
    preprocessor: LeakageSafePreprocessor
    model: object
    calibrator: object
    fit_metadata: dict

    def predict_scores(self, X):
        transformed = self.preprocessor.transform(X)
        scores = predict_fail_scores(self.model, transformed)
        if self.calibrator is not None:
            scores = self.calibrator.transform(scores)
        return np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)


def load_config(config_path=CONFIG_PATH):
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _normalized_k(value):
    if isinstance(value, str) and value.lower() == "all":
        return "all"
    return int(value)


def _candidate(model_name, strategy, feature_k, hyperparameters, calibration):
    return Candidate(
        model_name=model_name,
        imbalance_strategy=strategy,
        feature_selection_k=_normalized_k(feature_k),
        hyperparameters_json=json.dumps(hyperparameters or {}, sort_keys=True, separators=(",", ":")),
        calibration=calibration,
    )


def validate_model_strategy(config, model_name, strategy):
    matrix = config["compatibility"]["model_strategy"]
    if model_name not in matrix:
        raise ValueError(f"Model {model_name!r} is missing from the compatibility matrix.")
    allowed = matrix[model_name]
    if strategy not in allowed:
        raise ValueError(
            f"Rejected incompatible or no-op combination: {model_name} + {strategy}. "
            f"Allowed strategies: {', '.join(allowed)}"
        )


def build_candidates(config):
    search = config["search_space"]
    candidates = []
    for model_name, model_spec in search["models"].items():
        for strategy in model_spec["strategies"]:
            validate_model_strategy(config, model_name, strategy)
            for feature_k in search["feature_selection_k"]:
                for hyperparameters in model_spec["hyperparameters"]:
                    for calibration in search["calibration_methods"]:
                        candidates.append(
                            _candidate(model_name, strategy, feature_k, hyperparameters, calibration)
                        )
    if not candidates:
        raise ValueError("The configured search space produced no candidates.")
    return candidates


def primary_baseline_candidate(config):
    baseline = config["selection"]["primary_baseline"]
    validate_model_strategy(config, baseline["model_name"], baseline["imbalance_strategy"])
    return _candidate(
        baseline["model_name"],
        baseline["imbalance_strategy"],
        baseline["feature_selection_k"],
        baseline.get("hyperparameters", {}),
        baseline["calibration"],
    )


def compatibility_rows(config):
    matrix = config["compatibility"]["model_strategy"]
    strategies = config["compatibility"]["known_strategies"]
    rows = []
    for model_name, allowed in matrix.items():
        for strategy in strategies:
            is_allowed = strategy in allowed
            rows.append(
                {
                    "model_name": model_name,
                    "imbalance_strategy": strategy,
                    "allowed": is_allowed,
                    "reason": "supported" if is_allowed else "rejected_incompatible_or_no_op",
                }
            )
    return rows


def make_outer_splits(config, X, y):
    outer = config["split"]["outer_cv"]
    splitter_type = outer["type"]
    n_splits = int(outer["n_splits"])
    random_state = int(outer["random_state"])
    if splitter_type == "repeated_stratified_kfold":
        splitter = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=int(outer["n_repeats"]),
            random_state=random_state,
        )
    elif splitter_type == "stratified_kfold":
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=bool(outer["shuffle"]),
            random_state=random_state if outer["shuffle"] else None,
        )
    else:
        raise ValueError(f"Unsupported outer CV type: {splitter_type}")
    return list(splitter.split(X, y))


def make_inner_splitter(config, outer_fold):
    inner = config["split"]["inner_cv"]
    if inner["type"] != "stratified_kfold":
        raise ValueError(f"Unsupported inner CV type: {inner['type']}")
    shuffle = bool(inner["shuffle"])
    random_state = int(inner["random_state"]) + int(outer_fold)
    return StratifiedKFold(
        n_splits=int(inner["n_splits"]),
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )


def _fit_base_candidate(config, candidate, X_train, y_train, seed):
    preprocessor = LeakageSafePreprocessor(feature_selection_k=candidate.feature_selection_k)
    X_model_prepared = preprocessor.fit_transform(X_train, y_train)
    X_resampled, y_resampled = apply_resampling(
        X_model_prepared,
        y_train,
        candidate.imbalance_strategy,
        seed,
    )
    model = make_model(
        candidate.model_name,
        seed,
        class_weight_mode=candidate.imbalance_strategy == "class_weight",
        y_train=y_train,
        n_jobs=int(config["runtime"]["n_jobs"]),
        hyperparameters=candidate.hyperparameters,
    )
    model.fit(X_resampled, y_resampled)
    return preprocessor, model


def fit_candidate(config, candidate, X_train, y_train, seed):
    """Fit a candidate; calibrated models use training-only inner OOF scores."""
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    calibrator = None
    calibration_folds = 0
    calibration_rows = 0

    if candidate.calibration != "none":
        calibration_config = config.get("split", {}).get(
            "calibration",
            config.get("temporal_split", {}).get("calibration", {}),
        )
        n_splits = int(calibration_config.get("n_splits", 3))
        if int(y_train.value_counts().min()) < n_splits:
            raise ValueError(
                "Inner OOF calibration requires at least n_splits observations in each class."
            )
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=bool(calibration_config.get("shuffle", True)),
            random_state=(
                int(calibration_config.get("random_state", 4100)) + int(seed)
                if bool(calibration_config.get("shuffle", True))
                else None
            ),
        )
        oof_scores = np.full(len(y_train), np.nan, dtype=float)
        for calibration_fold, (fit_indices, holdout_indices) in enumerate(
            splitter.split(X_train, y_train)
        ):
            fold_seed = int(seed) * 100 + calibration_fold
            fold_preprocessor, fold_model = _fit_base_candidate(
                config,
                candidate,
                X_train.iloc[fit_indices],
                y_train.iloc[fit_indices],
                fold_seed,
            )
            transformed_holdout = fold_preprocessor.transform(X_train.iloc[holdout_indices])
            oof_scores[holdout_indices] = predict_fail_scores(fold_model, transformed_holdout)
            calibration_folds += 1
        if np.isnan(oof_scores).any():
            raise RuntimeError("Inner OOF calibration did not score every training row exactly once.")
        calibrator = ScoreCalibrator(candidate.calibration).fit(oof_scores, y_train)
        calibration_rows = len(y_train)

    preprocessor, model = _fit_base_candidate(config, candidate, X_train, y_train, seed)
    metadata = {
        "calibration_source": (
            "inner_oof_training_predictions" if calibrator is not None else "none"
        ),
        "calibration_oof_rows": int(calibration_rows),
        "calibration_oof_folds": int(calibration_folds),
        "model_fit_rows": int(len(y_train)),
    }
    return FittedCandidate(preprocessor, model, calibrator, metadata)


def _metric_row(y_true, scores, threshold, config, baseline_prevalence=None):
    cost = config["selection"]["cost"]
    row = score_at_threshold(
        y_true,
        scores,
        threshold,
        fn_cost=int(cost["false_negative"]),
        fp_cost=int(cost["false_positive"]),
    )
    row["cost_per_sample"] = float(row["cost_score"] / len(y_true))
    if baseline_prevalence is None:
        baseline_prevalence = float(np.mean(y_true))
    row.update(calibration_metrics(y_true, scores, baseline_prevalence))
    row.update(ranking_metrics(y_true, scores))
    return row


def _sort_spec(config, include_candidate_id=False):
    selection = config["selection"]
    specs = [
        {
            "metric": selection["primary_metric"],
            "direction": selection["primary_direction"],
        }
    ]
    specs.extend(selection["tie_breaking"])
    unique = []
    seen = set()
    for spec in specs:
        if spec["metric"] not in seen:
            unique.append(spec)
            seen.add(spec["metric"])
    if include_candidate_id:
        final_tie_breaker = selection["final_tie_breaker"]
        if final_tie_breaker != "candidate_id":
            raise ValueError(f"Unsupported final tie-breaker: {final_tie_breaker}")
        unique.append({"metric": final_tie_breaker, "direction": "minimize"})
    return unique


def choose_threshold(config, y_true, scores):
    threshold_config = config["selection"]["thresholds"]
    thresholds = threshold_candidates(scores, threshold_config)
    rows = []
    for threshold in thresholds:
        rows.append(_metric_row(y_true, scores, threshold, config))
    frame = pd.DataFrame(rows)
    specs = _sort_spec(config)
    missing = [spec["metric"] for spec in specs if spec["metric"] not in frame]
    if missing:
        raise ValueError(f"Selection metrics are unavailable: {missing}")
    frame = frame.sort_values(
        [spec["metric"] for spec in specs],
        ascending=[spec["direction"] == "minimize" for spec in specs],
        kind="mergesort",
    )
    selected = frame.iloc[0].to_dict()
    tie_columns = [spec["metric"] for spec in specs if spec["metric"] != "threshold"]
    tied = np.ones(len(frame), dtype=bool)
    for column in tie_columns:
        tied &= np.isclose(
            frame[column].to_numpy(dtype=float),
            float(selected[column]),
            equal_nan=True,
        )
    selected_threshold = float(selected["threshold"])
    lower_hit = np.isclose(selected_threshold, float(np.min(thresholds)))
    upper_hit = np.isclose(selected_threshold, float(np.max(thresholds)))
    selected.update(
        {
            "threshold_search_method": threshold_config.get("method", "unique_scores"),
            "threshold_candidate_count": int(len(thresholds)),
            "threshold_boundary_hit": bool(lower_hit or upper_hit),
            "threshold_boundary_side": (
                "both" if lower_hit and upper_hit else "lower" if lower_hit else "upper" if upper_hit else "none"
            ),
            "threshold_tie_count": int(tied.sum()),
            "threshold_tie_breaking": " -> ".join(
                f"{spec['metric']}:{spec['direction']}" for spec in specs
            ),
        }
    )
    return selected


def evaluate_candidate_inner(config, candidate, X_outer_train, y_outer_train, outer_fold):
    scores = np.full(len(y_outer_train), np.nan, dtype=float)
    splitter = make_inner_splitter(config, outer_fold)
    fold_count = 0
    for inner_fold, (fit_indices, validation_indices) in enumerate(
        splitter.split(X_outer_train, y_outer_train)
    ):
        seed = int(config["split"]["inner_cv"]["random_state"]) + outer_fold * 100 + inner_fold
        fitted = fit_candidate(
            config,
            candidate,
            X_outer_train.iloc[fit_indices],
            y_outer_train.iloc[fit_indices],
            seed,
        )
        scores[validation_indices] = fitted.predict_scores(X_outer_train.iloc[validation_indices])
        fold_count += 1
    if np.isnan(scores).any():
        raise RuntimeError("Inner CV did not produce exactly one OOF score for every outer-training row.")
    selected_threshold = choose_threshold(config, y_outer_train, scores)
    row = candidate.as_dict()
    row.update({f"inner_oof_{key}": value for key, value in selected_threshold.items()})
    row["selected_threshold"] = float(selected_threshold["threshold"])
    row["inner_fold_count"] = fold_count
    row["inner_oof_rows"] = len(y_outer_train)
    row["status"] = "success"
    row["message"] = ""
    return row


def _rank_successful(config, trace):
    successful = trace[trace["status"] == "success"].copy()
    if successful.empty:
        messages = "; ".join(trace["message"].dropna().astype(str).head(3))
        raise RuntimeError(f"No inner-CV candidate completed successfully. {messages}")
    specs = _sort_spec(config, include_candidate_id=True)
    columns = [
        f"inner_oof_{spec['metric']}" if spec["metric"] != "candidate_id" else "candidate_id"
        for spec in specs
    ]
    successful = successful.sort_values(
        columns,
        ascending=[spec["direction"] == "minimize" for spec in specs],
        kind="mergesort",
    )
    successful["candidate_rank"] = np.arange(1, len(successful) + 1)
    return successful


def select_candidate(config, candidates, X_outer_train, y_outer_train, outer_fold, search_scope):
    rows = []
    for candidate in candidates:
        try:
            row = evaluate_candidate_inner(
                config,
                candidate,
                X_outer_train,
                y_outer_train,
                outer_fold,
            )
        except Exception as exc:
            row = candidate.as_dict()
            row.update(
                {
                    "status": "failed",
                    "message": str(exc),
                    "selected_threshold": float("nan"),
                }
            )
        row["outer_fold"] = outer_fold
        row["search_scope"] = search_scope
        rows.append(row)
    trace = pd.DataFrame(rows)
    ranked = _rank_successful(config, trace)
    ranks = ranked.set_index("candidate_id")["candidate_rank"]
    trace["candidate_rank"] = trace["candidate_id"].map(ranks)
    selected_id = ranked.iloc[0]["candidate_id"]
    trace["selected"] = trace["candidate_id"] == selected_id
    selected_row = trace[trace["selected"]].iloc[0].to_dict()
    selected_candidate = next(item for item in candidates if item.candidate_id == selected_id)
    return selected_candidate, selected_row, trace.to_dict("records")


def _selection_output(row, candidate, role, repeat_index, fold_in_repeat):
    output = candidate.as_dict()
    output.update(
        {
            "protocol": "random_stratified_nested_cv_secondary",
            "evaluation_role": role,
            "outer_fold": int(row["outer_fold"]),
            "outer_repeat": repeat_index,
            "fold_in_repeat": fold_in_repeat,
            "selected_threshold": float(row["selected_threshold"]),
            "inner_primary_metric": row[
                f"inner_oof_{row['primary_metric_name']}"
            ],
            "primary_metric_name": row["primary_metric_name"],
            "threshold_search_method": row.get("inner_oof_threshold_search_method"),
            "threshold_candidate_count": row.get("inner_oof_threshold_candidate_count"),
            "threshold_boundary_hit": row.get("inner_oof_threshold_boundary_hit"),
            "threshold_boundary_side": row.get("inner_oof_threshold_boundary_side"),
            "threshold_tie_count": row.get("inner_oof_threshold_tie_count"),
            "threshold_tie_breaking": row.get("inner_oof_threshold_tie_breaking"),
        }
    )
    return output


def evaluate_outer_fold(config, X, y, train_indices, test_indices, outer_fold, candidates=None):
    X_outer_train = X.iloc[train_indices].reset_index(drop=True)
    y_outer_train = y.iloc[train_indices].reset_index(drop=True)
    X_outer_test = X.iloc[test_indices].reset_index(drop=True)
    y_outer_test = y.iloc[test_indices].reset_index(drop=True)
    candidates = candidates or build_candidates(config)

    selected, selected_row, search_trace = select_candidate(
        config,
        candidates,
        X_outer_train,
        y_outer_train,
        outer_fold,
        "model_selection",
    )
    baseline = primary_baseline_candidate(config)
    if baseline.candidate_id == selected.candidate_id:
        baseline_row = dict(selected_row)
        baseline_trace = []
    else:
        baseline, baseline_row, baseline_trace = select_candidate(
            config,
            [baseline],
            X_outer_train,
            y_outer_train,
            outer_fold,
            "primary_baseline",
        )

    n_splits = int(config["split"]["outer_cv"]["n_splits"])
    repeat_index = outer_fold // n_splits
    fold_in_repeat = outer_fold % n_splits
    traces = search_trace + baseline_trace
    selections = []
    predictions = []
    metrics = []
    primary_metric_name = config["selection"]["primary_metric"]

    for role, candidate, row in [
        ("selected_procedure", selected, selected_row),
        ("primary_baseline", baseline, baseline_row),
    ]:
        row["primary_metric_name"] = primary_metric_name
        fitted = fit_candidate(
            config,
            candidate,
            X_outer_train,
            y_outer_train,
            int(config["split"]["outer_cv"]["random_state"]) + outer_fold,
        )
        scores = fitted.predict_scores(X_outer_test)
        threshold = float(row["selected_threshold"])
        predictions_binary = (scores >= threshold).astype(int)
        selection = _selection_output(row, candidate, role, repeat_index, fold_in_repeat)
        selection.update(fitted.fit_metadata)
        selections.append(selection)

        metric_row = _metric_row(
            y_outer_test,
            scores,
            threshold,
            config,
            baseline_prevalence=float(y_outer_train.mean()),
        )
        metric_row.update(selection)
        metric_row["outer_train_rows"] = len(train_indices)
        metric_row["outer_test_rows"] = len(test_indices)
        metrics.append(metric_row)

        for position, source_index in enumerate(test_indices):
            prediction = selection.copy()
            prediction.update(
                {
                    "row_id": int(source_index),
                    "y_true": int(y_outer_test.iloc[position]),
                    "fail_score": float(scores[position]),
                    "y_pred": int(predictions_binary[position]),
                }
            )
            predictions.append(prediction)

    return {
        "inner_trace": traces,
        "selections": selections,
        "predictions": predictions,
        "metrics": metrics,
    }


def aggregate_metric_rows(config, outer_metrics):
    frame = pd.DataFrame(outer_metrics)
    metric_columns = [
        "recall",
        "precision",
        "f2_score",
        "average_precision",
        "pr_auc",
        "roc_auc",
        "balanced_accuracy",
        "mcc",
        "false_negative_rate",
        "cost_score",
        "cost_per_sample",
        "brier_score",
        "prevalence_baseline_brier_score",
        "brier_skill_score",
        "log_loss",
        "prevalence_baseline_log_loss",
        "calibration_intercept",
        "calibration_slope",
        "recall_at_top_5_percent",
        "recall_at_top_10_percent",
        "recall_at_top_20_percent",
    ]
    endpoint_map = endpoint_lookup(config["reporting"])
    rows = []
    for role, group in frame.groupby("evaluation_role"):
        for metric in metric_columns:
            values = pd.Series(group[metric], dtype=float).dropna()
            endpoint = endpoint_map.get(
                metric,
                {
                    "endpoint_role": "exploratory",
                    "claim_class": "descriptive",
                    "direction": "not_applicable",
                },
            )
            summary = {
                "mean": float(values.mean()) if len(values) else float("nan"),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "median": float(values.median()) if len(values) else float("nan"),
                "minimum": float(values.min()) if len(values) else float("nan"),
                "maximum": float(values.max()) if len(values) else float("nan"),
                "n": int(len(values)),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "summary_type": "descriptive_correlated_outer_folds",
                "evaluation_role": role,
                "metric": metric,
                "endpoint_role": endpoint["endpoint_role"],
                "claim_class": endpoint["claim_class"],
                "direction": endpoint["direction"],
                "protocol": "random_stratified_nested_cv_secondary",
            }
            rows.append(summary)
    return rows


def statistical_inference_rows(config, outer_metrics):
    frame = pd.DataFrame(outer_metrics)
    specs = endpoint_specs(config["reporting"])
    inference_config = config["reporting"].get("inference", {})
    confidence = float(inference_config.get("confidence", 0.95))
    rows = []
    for spec in specs:
        metric = spec["metric"]
        if metric not in frame.columns:
            raise ValueError(f"Configured endpoint is unavailable: {metric}")
        paired = frame.pivot(index="outer_fold", columns="evaluation_role", values=metric)
        size_rows = (
            frame[frame["evaluation_role"] == "selected_procedure"]
            .set_index("outer_fold")[["outer_train_rows", "outer_test_rows"]]
            .reindex(paired.index)
        )
        selected_values = paired["selected_procedure"]
        baseline_values = paired["primary_baseline"]
        if spec["endpoint_role"] == "exploratory":
            differences = (selected_values - baseline_values).dropna()
            standard_deviation = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
            effect = float(differences.mean()) if len(differences) else float("nan")
            inference = {
                "effect_estimate": effect,
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "standardized_paired_effect": (
                    float(effect / standard_deviation)
                    if standard_deviation > 0.0
                    else float("nan")
                ),
                "raw_p_value": float("nan"),
                "n_pairs": int(len(differences)),
                "inference_method": "descriptive_paired_difference_only",
                "dependence_correction": float("nan"),
            }
        else:
            inference = corrected_resampled_paired_inference(
                selected_values,
                baseline_values,
                size_rows["outer_train_rows"],
                size_rows["outer_test_rows"],
                confidence=confidence,
            )
        effect = inference["effect_estimate"]
        favors_selected = (
            effect < 0.0 if spec["direction"] == "minimize" else effect > 0.0
        )
        inference.update(
            {
                "protocol": "random_stratified_nested_cv_secondary",
                "comparison": "selected_procedure_minus_primary_baseline",
                "metric": metric,
                "endpoint_role": spec["endpoint_role"],
                "claim_class": spec["claim_class"],
                "direction": spec["direction"],
                "effect_definition": "selected_procedure - primary_baseline",
                "effect_favors_selected": bool(favors_selected),
                "confidence_level": confidence,
            }
        )
        rows.append(inference)
    return apply_endpoint_multiplicity(rows)


def _results_dir(config):
    configured = Path(config["outputs"]["results_dir"])
    path = configured if configured.is_absolute() else REPO_ROOT / configured
    allowed_root = (REPO_ROOT / "results" / "research_v3").resolve()
    path = path.resolve()
    try:
        path.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError("Nested protocol outputs must be under results/research_v3.") from exc
    return path


def run(config):
    results_dir = _results_dir(config)
    if any((results_dir / name).exists() for name in REQUIRED_OUTPUTS):
        raise FileExistsError(
            f"Refusing to overwrite an existing nested run in {results_dir}. "
            "Choose a new results_dir."
        )
    recorder = start_run(
        config,
        REPO_ROOT,
        results_dir,
        protocol="random_stratified_nested_cv_secondary",
    )
    candidates = build_candidates(config)
    baseline = primary_baseline_candidate(config)
    X, y = load_dataset_from_config(config["data"], REPO_ROOT)
    splits = make_outer_splits(config, X, y)

    all_trace = []
    all_selections = []
    all_predictions = []
    all_metrics = []
    for outer_fold, (train_indices, test_indices) in enumerate(splits):
        print(f"[outer fold {outer_fold + 1}/{len(splits)}] selecting on inner CV")
        output = evaluate_outer_fold(
            config,
            X,
            y,
            train_indices,
            test_indices,
            outer_fold,
            candidates=candidates,
        )
        all_trace.extend(output["inner_trace"])
        all_selections.extend(output["selections"])
        all_predictions.extend(output["predictions"])
        all_metrics.extend(output["metrics"])

    pd.DataFrame(all_trace).to_csv(results_dir / "inner_selection_trace.csv", index=False)
    pd.DataFrame(all_selections).to_csv(results_dir / "outer_fold_selections.csv", index=False)
    pd.DataFrame(all_predictions).to_csv(results_dir / "outer_test_predictions.csv", index=False)
    pd.DataFrame(all_metrics).to_csv(results_dir / "outer_test_metrics.csv", index=False)
    pd.DataFrame(aggregate_metric_rows(config, all_metrics)).to_csv(
        results_dir / "aggregate_metrics.csv", index=False
    )
    pd.DataFrame(statistical_inference_rows(config, all_metrics)).to_csv(
        results_dir / "statistical_inference.csv", index=False
    )
    pd.DataFrame(compatibility_rows(config)).to_csv(
        results_dir / "model_strategy_compatibility.csv", index=False
    )
    primary_endpoint = endpoint_specs(config["reporting"])[0]
    metadata = {
        "protocol": "random_stratified_nested_cv_secondary",
        "git_sha": recorder.git["sha"],
        "git_dirty": recorder.git["dirty"],
        "config_sha256": recorder.config_sha256,
        "outer_fold_count": len(splits),
        "candidate_count": len(candidates),
        "primary_metric": config["selection"]["primary_metric"],
        "unique_primary_endpoint": primary_endpoint["metric"],
        "primary_claim_class": primary_endpoint["claim_class"],
        "secondary_multiplicity_correction": "holm",
        "outer_fold_metrics_treated_as_iid": False,
        "inference_method": "corrected_resampled_t",
        "primary_baseline_candidate_id": baseline.candidate_id,
    }
    pd.DataFrame([metadata]).to_csv(results_dir / "run_metadata.csv", index=False)
    recorder.complete(metadata)
    print(f"Nested evaluation completed. Smoke/formal artifacts saved to {results_dir}.")
    return results_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run nested SECOM model-selection evaluation.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--results-dir")
    return parser.parse_args(argv)


def apply_cli_overrides(config, args):
    config = copy.deepcopy(config)
    if args.smoke_test:
        config["split"]["outer_cv"].update(
            {"type": "stratified_kfold", "n_splits": 2, "shuffle": True}
        )
        config["split"]["outer_cv"].pop("n_repeats", None)
        config["split"]["inner_cv"]["n_splits"] = 2
        config["search_space"]["feature_selection_k"] = [40]
        config["search_space"]["calibration_methods"] = ["none"]
        config["search_space"]["models"] = {
            "logistic_regression": {
                "strategies": ["no_resampling"],
                "hyperparameters": [{"C": 1.0, "solver": "liblinear"}],
            }
        }
        config["runtime"]["n_jobs"] = 1
        config["reporting"]["bootstrap"]["n_iterations"] = 100
        config["outputs"]["results_dir"] = "results/research_v3/smoke"
    if args.results_dir:
        config["outputs"]["results_dir"] = args.results_dir
    return config


def main(argv=None):
    args = parse_args(argv)
    config = apply_cli_overrides(load_config(args.config), args)
    run(config)


if __name__ == "__main__":
    main()
