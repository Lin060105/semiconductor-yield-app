import argparse
from pathlib import Path

import joblib
import pandas as pd

from experiments.data_pipeline import load_dataset_from_config, prepare_seed_data_from_frame
from experiments.metrics import select_threshold_on_validation, threshold_values
from experiments.modeling import apply_resampling, make_model, predict_fail_scores
from experiments.research_runner import REPO_ROOT, load_config, primary_cost


def parse_args():
    parser = argparse.ArgumentParser(description="Export one reproducible research v2 model artifact.")
    parser.add_argument("--results-dir", default=None, help="Directory containing best_model_summary.csv.")
    parser.add_argument("--seed", type=int, default=None, help="Seed to export. Defaults to the first configured seed.")
    parser.add_argument("--output", default="output/research_v2_best_model.joblib", help="Output joblib path.")
    return parser.parse_args()


def load_best_setting(results_dir):
    summary_path = Path(results_dir) / "best_model_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run python run_research_v2.py first. Missing: {summary_path}")
    best = pd.read_csv(summary_path).iloc[0]
    return best["model_name"], best["sampling_method"]


def main():
    args = parse_args()
    config = load_config()
    results_dir = REPO_ROOT / (args.results_dir or config["outputs"]["results_dir"])
    output_path = REPO_ROOT / args.output
    seed = args.seed if args.seed is not None else int(config["experiment"]["seeds"][0])
    model_name, sampling_method = load_best_setting(results_dir)
    fn_cost, fp_cost = primary_cost(config)

    X, y = load_dataset_from_config(config["data"], REPO_ROOT)
    prepared = prepare_seed_data_from_frame(
        X,
        y,
        seed,
        config["experiment"]["feature_selection_k"],
        split_config=config["split"]["holdout"],
    )
    X_resampled, y_resampled = apply_resampling(prepared.X_train, prepared.y_train, sampling_method, seed)
    model = make_model(
        model_name,
        seed,
        class_weight_mode=sampling_method == "class_weight",
        y_train=prepared.y_train,
        n_jobs=config["runtime"].get("n_jobs", -1),
    )
    model.fit(X_resampled, y_resampled)

    val_scores = predict_fail_scores(model, prepared.X_val)
    selected, _ = select_threshold_on_validation(
        prepared.y_val,
        val_scores,
        threshold_values(config["experiment"]["thresholds"]),
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )

    artifact = {
        "preprocessor": prepared.preprocessor,
        "model": model,
        "selected_threshold": float(selected["threshold"]),
        "feature_names": prepared.feature_names,
        "metadata": {
            "model_name": model_name,
            "sampling_method": sampling_method,
            "seed": seed,
            "fn_cost": fn_cost,
            "fp_cost": fp_cost,
            "data_source": config["data"].get("source", "processed_csv"),
            "note": "Research artifact for reproducibility; not fab-validated for production deployment.",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    print(f"Exported research model artifact to {output_path}")


if __name__ == "__main__":
    main()
