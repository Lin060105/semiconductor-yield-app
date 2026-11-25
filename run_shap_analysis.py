from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml

from experiments.data_pipeline import load_dataset_from_config, prepare_seed_data_from_frame
from experiments.modeling import apply_resampling, make_model, predict_fail_scores
from experiments.reproducibility import start_run


REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "config_research_v2.yaml"


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def class_one_shap_values(shap_values):
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])

    values = np.asarray(shap_values)
    if values.ndim == 3 and values.shape[2] == 2:
        return values[:, :, 1]
    if values.ndim == 3 and values.shape[0] == 2:
        return values[1]
    return values


def choose_random_forest_sampling(results_dir):
    summary_path = results_dir / "best_model_summary.csv"
    if not summary_path.exists():
        return "no_resampling"

    summary = pd.read_csv(summary_path)
    rf_summary = summary[summary["model_name"] == "random_forest"]
    if rf_summary.empty:
        return "no_resampling"
    return rf_summary.sort_values(["cost_score_mean", "false_negative_rate_mean"]).iloc[0]["sampling_method"]


def plot_stability(stability, output_path, top_n):
    plot_data = stability.head(top_n).sort_values("selection_count")
    plt.figure(figsize=(8, 6))
    plt.barh(plot_data["feature"], plot_data["selection_count"], color="#3465a4")
    plt.xlabel("Times selected in top features across seeds")
    plt.title("Global SHAP Feature Stability")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_fail_pass_difference(diff_frame, output_path, top_n):
    plot_data = diff_frame.reindex(diff_frame["mean_abs_difference"].abs().sort_values().tail(top_n).index)
    plt.figure(figsize=(8, 6))
    colors = np.where(plot_data["mean_abs_difference"] >= 0, "#b2182b", "#2166ac")
    plt.barh(plot_data["feature"], plot_data["mean_abs_difference"], color=colors)
    plt.xlabel("Mean |SHAP| difference: Fail minus Pass")
    plt.title("SHAP Difference Between Failed and Passed Wafers")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def run_seed_shap(config, X, y, seed, sampling_method):
    prepared = prepare_seed_data_from_frame(
        X,
        y,
        seed,
        config["experiment"]["feature_selection_k"],
        split_config=config["split"]["holdout"],
    )
    X_resampled, y_resampled = apply_resampling(prepared.X_train, prepared.y_train, sampling_method, seed)
    model = make_model("random_forest", seed, class_weight_mode=sampling_method == "class_weight", y_train=prepared.y_train)
    model.fit(X_resampled, y_resampled)

    max_samples = int(config["shap"].get("max_samples", 300))
    X_shap = prepared.X_test.head(max_samples)
    y_shap = prepared.y_test.iloc[: len(X_shap)].to_numpy()

    explainer = shap.TreeExplainer(model)
    shap_values = class_one_shap_values(explainer.shap_values(X_shap))
    fail_scores = predict_fail_scores(model, X_shap)

    return prepared, X_shap, y_shap, shap_values, fail_scores


def main():
    config = load_config()
    results_dir = REPO_ROOT / config["outputs"]["results_dir"]
    recorder = start_run(
        config,
        REPO_ROOT,
        results_dir,
        protocol="research_v2_shap_diagnostic",
        provenance_filename="shap_run_provenance.json",
    )
    top_n = int(config["shap"].get("top_n", 20))
    local_cases = int(config["shap"].get("local_cases", 3))
    sampling_method = choose_random_forest_sampling(results_dir)
    X, y = load_dataset_from_config(config["data"], REPO_ROOT)

    top_rows = []
    diff_rows = []
    local_rows = []
    last_summary_payload = None

    for seed in config["experiment"]["seeds"]:
        print(f"[seed {seed}] running SHAP analysis with random_forest + {sampling_method}")
        prepared, X_shap, y_shap, shap_values, fail_scores = run_seed_shap(config, X, y, seed, sampling_method)
        abs_values = np.abs(shap_values)
        mean_abs = abs_values.mean(axis=0)

        ranking = pd.DataFrame({"feature": X_shap.columns, "mean_abs_shap": mean_abs})
        ranking = ranking.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        for rank, row in ranking.head(top_n).iterrows():
            top_rows.append(
                {
                    "seed": seed,
                    "rank": rank + 1,
                    "feature": row["feature"],
                    "mean_abs_shap": row["mean_abs_shap"],
                    "sampling_method": sampling_method,
                }
            )

        fail_mask = y_shap == 1
        pass_mask = y_shap == 0
        fail_mean = abs_values[fail_mask].mean(axis=0) if fail_mask.any() else np.zeros(abs_values.shape[1])
        pass_mean = abs_values[pass_mask].mean(axis=0) if pass_mask.any() else np.zeros(abs_values.shape[1])
        for feature, fail_value, pass_value in zip(X_shap.columns, fail_mean, pass_mean):
            diff_rows.append(
                {
                    "seed": seed,
                    "feature": feature,
                    "fail_mean_abs_shap": fail_value,
                    "pass_mean_abs_shap": pass_value,
                    "mean_abs_difference": fail_value - pass_value,
                    "sampling_method": sampling_method,
                }
            )

        top_case_positions = np.argsort(fail_scores)[::-1][:local_cases]
        for case_rank, pos in enumerate(top_case_positions, start=1):
            feature_order = np.argsort(np.abs(shap_values[pos]))[::-1][:10]
            for feature_rank, feature_pos in enumerate(feature_order, start=1):
                local_rows.append(
                    {
                        "seed": seed,
                        "case_rank": case_rank,
                        "wafer_index": int(X_shap.index[pos]),
                        "actual_label": int(y_shap[pos]),
                        "fail_probability": float(fail_scores[pos]),
                        "feature_rank": feature_rank,
                        "feature": X_shap.columns[feature_pos],
                        "feature_value_after_preprocessing": float(X_shap.iloc[pos, feature_pos]),
                        "shap_value": float(shap_values[pos, feature_pos]),
                    }
                )

        last_summary_payload = (X_shap, shap_values)

    top_df = pd.DataFrame(top_rows)
    diff_df = pd.DataFrame(diff_rows)
    local_df = pd.DataFrame(local_rows)

    top_df.to_csv(results_dir / "shap_top20_by_seed.csv", index=False)
    diff_df.to_csv(results_dir / "shap_fail_pass_difference_by_seed.csv", index=False)
    local_df.to_csv(results_dir / "local_explanation_case_studies.csv", index=False)

    stability = top_df.groupby("feature", as_index=False).agg(
        selection_count=("seed", "nunique"),
        mean_rank=("rank", "mean"),
        mean_abs_shap=("mean_abs_shap", "mean"),
    )
    stability = stability.sort_values(["selection_count", "mean_abs_shap"], ascending=[False, False])
    stability.to_csv(results_dir / "shap_top20_stability.csv", index=False)

    diff_summary = diff_df.groupby("feature", as_index=False).agg(
        fail_mean_abs_shap=("fail_mean_abs_shap", "mean"),
        pass_mean_abs_shap=("pass_mean_abs_shap", "mean"),
        mean_abs_difference=("mean_abs_difference", "mean"),
    )
    diff_summary = diff_summary.sort_values("mean_abs_difference", ascending=False)
    diff_summary.to_csv(results_dir / "shap_fail_pass_difference.csv", index=False)

    plot_stability(stability, results_dir / "shap_top20_stability.png", top_n)
    plot_fail_pass_difference(diff_summary, results_dir / "shap_fail_vs_pass_difference.png", top_n)

    if last_summary_payload is not None:
        X_shap, shap_values = last_summary_payload
        shap.summary_plot(shap_values, X_shap, show=False, max_display=top_n)
        plt.tight_layout()
        plt.savefig(results_dir / "shap_global_summary.png", dpi=160, bbox_inches="tight")
        plt.close()

    recorder.complete(
        {
            "seed_count": len(config["experiment"]["seeds"]),
            "sampling_method": sampling_method,
            "interpretation": "diagnostic association; not causal evidence",
        }
    )
    print(f"SHAP analysis completed. Results saved to {results_dir}.")


if __name__ == "__main__":
    main()
