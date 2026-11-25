import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from sklearn.calibration import CalibratedClassifierCV

try:
    from sklearn.frozen import FrozenEstimator
except Exception:  # pragma: no cover - available only in newer scikit-learn
    FrozenEstimator = None

from experiments.data_pipeline import load_dataset_from_config, prepare_seed_data_from_frame
from experiments.metrics import (
    brier_score,
    bootstrap_mean_ci,
    calibration_bins,
    choose_threshold_by_metric,
    cumulative_gain_rows,
    paired_wilcoxon,
    ranking_metrics,
    score_at_threshold,
    select_threshold_on_validation,
    sweep_thresholds,
    threshold_values,
)
from experiments.modeling import apply_resampling, make_model, predict_fail_scores
from experiments.reproducibility import start_run


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config_research_v2.yaml"

REQUIRED_OUTPUTS = [
    "experiment_results.csv",
    "best_model_summary.csv",
    "run_provenance.json",
    "output_manifest.json",
]

METRIC_COLUMNS = [
    "selected_threshold",
    "recall",
    "precision",
    "f2_score",
    "pr_auc",
    "roc_auc",
    "balanced_accuracy",
    "mcc",
    "false_negative_rate",
    "cost_score",
    "brier_score",
    "sigmoid_calibrated_brier_score",
    "recall_at_top_5_percent",
    "recall_at_top_10_percent",
    "recall_at_top_20_percent",
]


def load_config(config_path=CONFIG_PATH):
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run leakage-safe SECOM yield experiments.")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Research v2 YAML config path.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a small deterministic experiment subset.")
    parser.add_argument("--results-dir", help="Override the configured output directory.")
    parser.add_argument("--max-seeds", type=int, help="Use only the first N configured seeds.")
    parser.add_argument("--models", help="Comma-separated model list override.")
    parser.add_argument("--sampling-methods", help="Comma-separated sampling method override.")
    return parser.parse_args(argv)


def comma_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def apply_cli_overrides(config, args):
    if args.smoke_test:
        config["experiment"]["seeds"] = config["experiment"]["seeds"][:1]
        config["experiment"]["models"] = ["logistic_regression", "random_forest"]
        config["experiment"]["sampling_methods"] = ["no_resampling", "class_weight"]
        config["outputs"]["results_dir"] = "results/research_v2_smoke"
        config["experiment"]["bootstrap"]["n_iterations"] = 200

    if args.max_seeds is not None:
        config["experiment"]["seeds"] = config["experiment"]["seeds"][: args.max_seeds]
    if args.models:
        config["experiment"]["models"] = comma_list(args.models)
    if args.sampling_methods:
        config["experiment"]["sampling_methods"] = comma_list(args.sampling_methods)
    if args.results_dir:
        config["outputs"]["results_dir"] = args.results_dir
    return config


def primary_cost(config):
    cost = config["experiment"]["cost"]
    return int(cost["false_negative"]), int(cost["false_positive"])


def configured_cost_ratios(config):
    ratios = config["experiment"].get("cost_ratios")
    if not ratios:
        fn_cost, fp_cost = primary_cost(config)
        ratios = [{"false_negative": fn_cost, "false_positive": fp_cost}]
    return [(int(item["false_negative"]), int(item["false_positive"])) for item in ratios]


def ratio_label(fn_cost, fp_cost):
    return f"{fn_cost}:{fp_cost}"


def append_context(row, seed, model_name, sampling_method, split_name):
    row = dict(row)
    row.update(
        {
            "seed": seed,
            "model_name": model_name,
            "sampling_method": sampling_method,
            "split": split_name,
        }
    )
    return row


def write_dataset_summary(X, y, config, results_dir):
    summary = pd.DataFrame(
        [
            {
                "source": config["data"].get("source", "processed_csv"),
                "rows": len(y),
                "features": X.shape[1],
                "missing_values": int(X.isna().sum().sum()),
                "all_null_features_before_split": int(X.isna().all(axis=0).sum()),
                "pass_count": int((y == 0).sum()),
                "fail_count": int((y == 1).sum()),
                "fail_rate": float(y.mean()),
            }
        ]
    )
    summary.to_csv(results_dir / "dataset_summary.csv", index=False)
    return summary


def sigmoid_calibrated_scores(model, X_val, y_val, X_test):
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    else:
        try:
            calibrator = CalibratedClassifierCV(estimator=model, method="sigmoid", cv="prefit")
        except TypeError:
            calibrator = CalibratedClassifierCV(base_estimator=model, method="sigmoid", cv="prefit")
    calibrator.fit(X_val, y_val)
    return predict_fail_scores(calibrator, X_test)


def run_single_experiment(config, prepared, seed, model_name, sampling_method):
    fn_cost, fp_cost = primary_cost(config)
    thresholds = threshold_values(config["experiment"]["thresholds"])
    class_weight_mode = sampling_method == "class_weight"
    n_jobs = config["runtime"].get("n_jobs", -1)

    X_resampled, y_resampled = apply_resampling(
        prepared.X_train,
        prepared.y_train,
        sampling_method,
        seed,
    )
    model = make_model(
        model_name,
        seed,
        class_weight_mode=class_weight_mode,
        y_train=prepared.y_train,
        n_jobs=n_jobs,
    )
    model.fit(X_resampled, y_resampled)

    val_scores = predict_fail_scores(model, prepared.X_val)
    test_scores = predict_fail_scores(model, prepared.X_test)

    best_val, val_sweep = select_threshold_on_validation(
        prepared.y_val,
        val_scores,
        thresholds,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )
    test_sweep = sweep_thresholds(
        prepared.y_test,
        test_scores,
        thresholds,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )
    selected_threshold = float(best_val["threshold"])
    test_at_best = score_at_threshold(
        prepared.y_test,
        test_scores,
        selected_threshold,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )

    result = append_context(test_at_best, seed, model_name, sampling_method, "test")
    result["selected_threshold"] = selected_threshold
    result["validation_cost_at_selected_threshold"] = int(best_val["cost_score"])
    result["brier_score"] = brier_score(prepared.y_test, test_scores)
    result.update(ranking_metrics(prepared.y_test, test_scores))

    calibration_status = "success"
    try:
        calibrated_scores = sigmoid_calibrated_scores(model, prepared.X_val, prepared.y_val, prepared.X_test)
        result["sigmoid_calibrated_brier_score"] = brier_score(prepared.y_test, calibrated_scores)
    except Exception as exc:
        calibration_status = f"skipped: {exc}"
        calibrated_scores = None
        result["sigmoid_calibrated_brier_score"] = float("nan")
    result["sigmoid_calibration_status"] = calibration_status

    threshold_rows = []
    for row in val_sweep:
        threshold_rows.append(append_context(row, seed, model_name, sampling_method, "validation"))
    for row in test_sweep:
        threshold_rows.append(append_context(row, seed, model_name, sampling_method, "test"))

    cost_sensitivity_rows = []
    for ratio_fn_cost, ratio_fp_cost in configured_cost_ratios(config):
        ratio_best, _ = select_threshold_on_validation(
            prepared.y_val,
            val_scores,
            thresholds,
            fn_cost=ratio_fn_cost,
            fp_cost=ratio_fp_cost,
        )
        ratio_test = score_at_threshold(
            prepared.y_test,
            test_scores,
            ratio_best["threshold"],
            fn_cost=ratio_fn_cost,
            fp_cost=ratio_fp_cost,
        )
        ratio_test.update(
            {
                "seed": seed,
                "model_name": model_name,
                "sampling_method": sampling_method,
                "fn_cost": ratio_fn_cost,
                "fp_cost": ratio_fp_cost,
                "cost_ratio": ratio_label(ratio_fn_cost, ratio_fp_cost),
                "selected_threshold": float(ratio_best["threshold"]),
                "validation_cost_at_selected_threshold": int(ratio_best["cost_score"]),
            }
        )
        cost_sensitivity_rows.append(ratio_test)

    gain_rows = []
    for row in cumulative_gain_rows(prepared.y_test, test_scores):
        row.update({"seed": seed, "model_name": model_name, "sampling_method": sampling_method})
        gain_rows.append(row)

    calibration_rows = []
    for row in calibration_bins(
        prepared.y_test,
        test_scores,
        n_bins=int(config["experiment"]["calibration"].get("n_bins", 10)),
    ):
        row.update(
            {
                "seed": seed,
                "model_name": model_name,
                "sampling_method": sampling_method,
                "probability_source": "uncalibrated",
            }
        )
        calibration_rows.append(row)
    if calibrated_scores is not None:
        for row in calibration_bins(
            prepared.y_test,
            calibrated_scores,
            n_bins=int(config["experiment"]["calibration"].get("n_bins", 10)),
        ):
            row.update(
                {
                    "seed": seed,
                    "model_name": model_name,
                    "sampling_method": sampling_method,
                    "probability_source": "sigmoid_validation_calibrated",
                }
            )
            calibration_rows.append(row)

    return result, threshold_rows, gain_rows, cost_sensitivity_rows, calibration_rows


def plot_gain_curve(gain_frame, output_path, best_row):
    mean_gain = gain_frame.groupby("percentile", as_index=False)["cumulative_recall"].mean()
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    ax.plot(mean_gain["percentile"], mean_gain["cumulative_recall"], label="Model ranking", linewidth=2)
    ax.plot([0, 100], [0, 1], linestyle="--", color="gray", label="Random review")
    ax.set_xlabel("Reviewed wafer percentage")
    ax.set_ylabel("Cumulative fail recall")
    ax.set_title(f"Cumulative Gain: {best_row['model_name']} + {best_row['sampling_method']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)


def write_metric_ci_summary(results, results_dir, config):
    bootstrap_config = config["experiment"].get("bootstrap", {})
    rows = []
    for (model_name, sampling_method), group in results.groupby(["model_name", "sampling_method"]):
        for metric in METRIC_COLUMNS:
            if metric not in group.columns:
                continue
            stats_row = bootstrap_mean_ci(
                group[metric],
                confidence=float(bootstrap_config.get("confidence", 0.95)),
                n_bootstrap=int(bootstrap_config.get("n_iterations", 2000)),
                random_state=int(bootstrap_config.get("random_state", 123)),
            )
            stats_row.update({"model_name": model_name, "sampling_method": sampling_method, "metric": metric})
            rows.append(stats_row)
    ci = pd.DataFrame(rows)
    ci.to_csv(results_dir / "metric_ci_summary.csv", index=False)
    return ci


def write_summary_tables(results_dir, config):
    results = pd.read_csv(results_dir / "experiment_results.csv")
    metric_columns = [column for column in METRIC_COLUMNS if column in results.columns]
    summary = results.groupby(["model_name", "sampling_method"])[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index().sort_values(["cost_score_mean", "false_negative_rate_mean"])
    summary.to_csv(results_dir / "best_model_summary.csv", index=False)
    write_metric_ci_summary(results, results_dir, config)

    best = summary.iloc[0]
    gain = pd.read_csv(results_dir / "cumulative_gain_curves.csv")
    best_gain = gain[
        (gain["model_name"] == best["model_name"])
        & (gain["sampling_method"] == best["sampling_method"])
    ]
    if not best_gain.empty:
        plot_gain_curve(best_gain, results_dir / "cumulative_gain_curve_best.png", best)
    return summary


def write_paired_comparisons(results_dir, best_row):
    results = pd.read_csv(results_dir / "experiment_results.csv")
    best_model = best_row["model_name"]
    best_sampling = best_row["sampling_method"]
    best = results[(results["model_name"] == best_model) & (results["sampling_method"] == best_sampling)]
    baselines = [
        ("random_forest", "no_resampling"),
        ("logistic_regression", "no_resampling"),
    ]
    rows = []
    for baseline_model, baseline_sampling in baselines:
        baseline = results[
            (results["model_name"] == baseline_model)
            & (results["sampling_method"] == baseline_sampling)
        ]
        paired = best[["seed", "cost_score", "recall", "roc_auc", "pr_auc"]].merge(
            baseline[["seed", "cost_score", "recall", "roc_auc", "pr_auc"]],
            on="seed",
            suffixes=("_best", "_baseline"),
        )
        for metric in ["cost_score", "recall", "roc_auc", "pr_auc"]:
            test = paired_wilcoxon(paired[f"{metric}_best"], paired[f"{metric}_baseline"])
            rows.append(
                {
                    "best_model_name": best_model,
                    "best_sampling_method": best_sampling,
                    "baseline_model_name": baseline_model,
                    "baseline_sampling_method": baseline_sampling,
                    "metric": metric,
                    "best_mean": float(paired[f"{metric}_best"].mean()) if not paired.empty else float("nan"),
                    "baseline_mean": float(paired[f"{metric}_baseline"].mean()) if not paired.empty else float("nan"),
                    "mean_difference_best_minus_baseline": (
                        float((paired[f"{metric}_best"] - paired[f"{metric}_baseline"]).mean())
                        if not paired.empty
                        else float("nan")
                    ),
                    **test,
                    "test": "paired_wilcoxon_signed_rank",
                }
            )
    pd.DataFrame(rows).to_csv(results_dir / "paired_comparisons.csv", index=False)


def summarize_rows(frame, label, model_name, sampling_method):
    row = {
        "variant": label,
        "model_name": model_name,
        "sampling_method": sampling_method,
        "n_seeds": int(frame["seed"].nunique()) if "seed" in frame.columns and not frame.empty else 0,
    }
    for metric in ["recall", "precision", "f2_score", "roc_auc", "pr_auc", "false_negative_rate", "cost_score"]:
        row[f"{metric}_mean"] = float(frame[metric].mean()) if metric in frame and not frame.empty else float("nan")
        row[f"{metric}_std"] = float(frame[metric].std(ddof=1)) if metric in frame and len(frame) > 1 else float("nan")
    return row


def select_test_rows_by_validation_metric(threshold_sweep, best_model, best_sampling, metric_name):
    subset = threshold_sweep[
        (threshold_sweep["model_name"] == best_model)
        & (threshold_sweep["sampling_method"] == best_sampling)
    ]
    rows = []
    for seed, group in subset.groupby("seed"):
        val_rows = group[group["split"] == "validation"]
        test_rows = group[group["split"] == "test"]
        if val_rows.empty or test_rows.empty:
            continue
        selected = choose_threshold_by_metric(val_rows.to_dict("records"), metric_name, higher_is_better=True)
        match = test_rows[np.isclose(test_rows["threshold"], selected["threshold"])]
        if match.empty:
            continue
        test_row = match.iloc[0].to_dict()
        test_row["selected_threshold"] = float(selected["threshold"])
        test_row["validation_selection_metric"] = metric_name
        rows.append(test_row)
    return pd.DataFrame(rows)


def write_ablation_results(config, X, y, results_dir, best_row):
    results = pd.read_csv(results_dir / "experiment_results.csv")
    threshold_sweep = pd.read_csv(results_dir / "threshold_sweep.csv")
    best_model = best_row["model_name"]
    best_sampling = best_row["sampling_method"]
    rows = []

    full = results[(results["model_name"] == best_model) & (results["sampling_method"] == best_sampling)]
    rows.append(summarize_rows(full, "full_method", best_model, best_sampling))

    no_weight = results[(results["model_name"] == best_model) & (results["sampling_method"] == "no_resampling")]
    rows.append(summarize_rows(no_weight, "no_class_weight", best_model, "no_resampling"))
    rows.append(summarize_rows(no_weight, "no_resampling", best_model, "no_resampling"))

    fixed = threshold_sweep[
        (threshold_sweep["model_name"] == best_model)
        & (threshold_sweep["sampling_method"] == best_sampling)
        & (threshold_sweep["split"] == "test")
        & np.isclose(threshold_sweep["threshold"], 0.5)
    ]
    rows.append(summarize_rows(fixed, "fixed_threshold_0_5", best_model, best_sampling))

    f2_selected = select_test_rows_by_validation_metric(threshold_sweep, best_model, best_sampling, "f2_score")
    rows.append(summarize_rows(f2_selected, "no_cost_sensitive_threshold_validation_f2", best_model, best_sampling))

    no_selection_rows = []
    for seed in config["experiment"]["seeds"]:
        prepared = prepare_seed_data_from_frame(
            X,
            y,
            seed,
            feature_selection_k=None,
            split_config=config["split"]["holdout"],
        )
        result, _, _, _, _ = run_single_experiment(config, prepared, seed, best_model, best_sampling)
        no_selection_rows.append(result)
    no_selection = pd.DataFrame(no_selection_rows)
    rows.append(summarize_rows(no_selection, "no_feature_selection", best_model, best_sampling))

    pd.DataFrame(rows).to_csv(results_dir / "ablation_results.csv", index=False)


def write_cost_sensitivity_outputs(cost_sensitivity_rows, results_dir):
    by_seed = pd.DataFrame(cost_sensitivity_rows)
    by_seed.to_csv(results_dir / "cost_sensitivity_by_seed.csv", index=False)
    metric_columns = ["selected_threshold", "recall", "precision", "f2_score", "roc_auc", "pr_auc", "false_negative_rate", "cost_score"]
    summary = by_seed.groupby(["cost_ratio", "fn_cost", "fp_cost", "model_name", "sampling_method"])[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index().sort_values(["cost_ratio", "cost_score_mean", "false_negative_rate_mean"])
    summary["is_best_for_cost_ratio"] = summary.groupby("cost_ratio")["cost_score_mean"].rank(method="first") == 1
    summary.to_csv(results_dir / "cost_sensitivity.csv", index=False)


def write_calibration_summary(results_dir):
    results = pd.read_csv(results_dir / "experiment_results.csv")
    columns = ["brier_score", "sigmoid_calibrated_brier_score"]
    summary = results.groupby(["model_name", "sampling_method"])[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    status = results.groupby(["model_name", "sampling_method"], as_index=False)["sigmoid_calibration_status"].agg(
        lambda values: "; ".join(sorted(set(str(value) for value in values)))
    )
    summary = summary.reset_index().merge(status, on=["model_name", "sampling_method"], how="left")
    summary = summary.sort_values("brier_score_mean")
    summary.to_csv(results_dir / "calibration_summary.csv", index=False)


def write_run_metadata(config, results_dir, recorder):
    metadata = pd.DataFrame(
        [
            {
                "protocol": "research_v2_repeated_holdout",
                "git_sha": recorder.git["sha"],
                "git_dirty": recorder.git["dirty"],
                "config_sha256": recorder.config_sha256,
                "seed_count": len(config["experiment"]["seeds"]),
                "model_count": len(config["experiment"]["models"]),
                "sampling_method_count": len(config["experiment"]["sampling_methods"]),
                "data_source": config["data"].get("source", "processed_csv"),
            }
        ]
    )
    metadata.to_csv(results_dir / "run_metadata.csv", index=False)


def run(config):
    configured = Path(config["outputs"]["results_dir"])
    results_dir = configured if configured.is_absolute() else REPO_ROOT / configured
    if any((results_dir / name).exists() for name in REQUIRED_OUTPUTS):
        raise FileExistsError(
            f"Refusing to overwrite an existing research_v2 run in {results_dir}. "
            "Choose a new --results-dir."
        )
    recorder = start_run(
        config,
        REPO_ROOT,
        results_dir,
        protocol="research_v2_repeated_holdout",
    )

    X, y = load_dataset_from_config(config["data"], REPO_ROOT)
    write_dataset_summary(X, y, config, results_dir)

    result_rows = []
    threshold_rows = []
    gain_rows = []
    status_rows = []
    split_rows = []
    cost_sensitivity_rows = []
    calibration_rows = []
    feature_selection_k = config["experiment"]["feature_selection_k"]

    for seed in config["experiment"]["seeds"]:
        print(f"[seed {seed}] preparing leakage-safe raw-data split")
        prepared = prepare_seed_data_from_frame(
            X,
            y,
            seed,
            feature_selection_k,
            split_config=config["split"]["holdout"],
        )
        split_rows.append(prepared.split_counts)

        for model_name in config["experiment"]["models"]:
            for sampling_method in config["experiment"]["sampling_methods"]:
                label = f"{model_name} + {sampling_method}"
                print(f"[seed {seed}] running {label}")
                try:
                    result, sweep, gain, sensitivity, calibration = run_single_experiment(
                        config,
                        prepared,
                        seed,
                        model_name,
                        sampling_method,
                    )
                    result_rows.append(result)
                    threshold_rows.extend(sweep)
                    gain_rows.extend(gain)
                    cost_sensitivity_rows.extend(sensitivity)
                    calibration_rows.extend(calibration)
                    status_rows.append(
                        {
                            "seed": seed,
                            "model_name": model_name,
                            "sampling_method": sampling_method,
                            "status": "success",
                            "message": "",
                        }
                    )
                except Exception as exc:
                    status_rows.append(
                        {
                            "seed": seed,
                            "model_name": model_name,
                            "sampling_method": sampling_method,
                            "status": "skipped_or_failed",
                            "message": str(exc),
                        }
                    )
                    print(f"[seed {seed}] skipped {label}: {exc}")

    if not result_rows:
        raise RuntimeError("No experiment completed successfully.")

    pd.DataFrame(result_rows).to_csv(results_dir / "experiment_results.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(results_dir / "threshold_sweep.csv", index=False)
    pd.DataFrame(gain_rows).to_csv(results_dir / "cumulative_gain_curves.csv", index=False)
    pd.DataFrame(status_rows).to_csv(results_dir / "experiment_status.csv", index=False)
    pd.DataFrame(split_rows).to_csv(results_dir / "dataset_splits.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(results_dir / "calibration_curve.csv", index=False)

    summary = write_summary_tables(results_dir, config)
    summary.head(20).to_csv(results_dir / "top20_model_summary.csv", index=False)
    best = summary.iloc[0]
    write_paired_comparisons(results_dir, best)
    write_ablation_results(config, X, y, results_dir, best)
    write_cost_sensitivity_outputs(cost_sensitivity_rows, results_dir)
    write_calibration_summary(results_dir)
    write_run_metadata(config, results_dir, recorder)
    recorder.complete(
        {
            "seed_count": len(config["experiment"]["seeds"]),
            "successful_experiment_count": len(result_rows),
            "attempted_experiment_count": len(status_rows),
        }
    )
    print(f"Completed {len(result_rows)} experiments. Results saved to {results_dir}.")
    return results_dir


def main(argv=None):
    args = parse_args(argv)
    config = apply_cli_overrides(load_config(args.config), args)
    run(config)


if __name__ == "__main__":
    main()
