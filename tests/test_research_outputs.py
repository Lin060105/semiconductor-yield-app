import hashlib
import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "research_v2"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_research_v2_required_outputs_are_present_and_successful():
    required_files = [
        "dataset_summary.csv",
        "dataset_splits.csv",
        "experiment_results.csv",
        "experiment_status.csv",
        "best_model_summary.csv",
        "metric_ci_summary.csv",
        "paired_comparisons.csv",
        "ablation_results.csv",
        "cost_sensitivity.csv",
        "calibration_summary.csv",
        "paper_results_summary.md",
        "run_metadata.csv",
        "compact_snapshot_manifest.json",
    ]

    missing = [name for name in required_files if not (RESULTS_DIR / name).exists()]
    assert missing == []

    status = pd.read_csv(RESULTS_DIR / "experiment_status.csv")
    assert len(status) == 320
    assert set(status["status"]) == {"success"}


def test_research_v2_dataset_summary_matches_raw_secom_scope():
    summary = pd.read_csv(RESULTS_DIR / "dataset_summary.csv").iloc[0]

    assert summary["source"] == "raw_secom"
    assert int(summary["rows"]) == 1567
    assert int(summary["features"]) == 590
    assert int(summary["fail_count"]) == 104
    assert int(summary["pass_count"]) == 1463
    assert int(summary["missing_values"]) > 0


def test_research_v2_compact_snapshot_manifest_matches_files():
    manifest = json.loads(
        (RESULTS_DIR / "compact_snapshot_manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["historical_run_provenance_available"] is False
    for record in manifest["files"]:
        path = RESULTS_DIR / record["path"]
        assert path.stat().st_size == record["bytes"]
        assert file_sha256(path) == record["sha256"]


def test_research_v2_best_model_matches_cost_sensitivity_and_ci_summary():
    best = pd.read_csv(RESULTS_DIR / "best_model_summary.csv").iloc[0]
    ci = pd.read_csv(RESULTS_DIR / "metric_ci_summary.csv")
    cost_sensitivity = pd.read_csv(RESULTS_DIR / "cost_sensitivity.csv")

    assert best["model_name"] == "random_forest"
    assert best["sampling_method"] == "class_weight"

    default_cost_best = cost_sensitivity[
        (cost_sensitivity["cost_ratio"] == "100:5")
        & (cost_sensitivity["is_best_for_cost_ratio"])
    ].iloc[0]
    assert default_cost_best["model_name"] == best["model_name"]
    assert default_cost_best["sampling_method"] == best["sampling_method"]

    selected_recall_ci = ci[
        (ci["model_name"] == best["model_name"])
        & (ci["sampling_method"] == best["sampling_method"])
        & (ci["metric"] == "recall")
    ].iloc[0]
    assert round(float(selected_recall_ci["mean"]), 6) == round(float(best["recall_mean"]), 6)
    assert int(selected_recall_ci["n"]) == 10


def test_research_v2_threshold_and_ranking_claims_are_supported_by_outputs():
    best = pd.read_csv(RESULTS_DIR / "best_model_summary.csv").iloc[0]
    ablation = pd.read_csv(RESULTS_DIR / "ablation_results.csv")

    assert round(float(best["selected_threshold_mean"]), 3) == 0.075
    assert float(best["recall_at_top_20_percent_mean"]) > 0.40

    fixed_threshold = ablation[ablation["variant"] == "fixed_threshold_0_5"].iloc[0]
    assert float(fixed_threshold["recall_mean"]) < 0.02
    assert float(fixed_threshold["false_negative_rate_mean"]) > 0.98


def test_shap_is_not_reported_as_formal_research_v2_result_until_artifacts_exist():
    shap_outputs = list(RESULTS_DIR.glob("shap_*"))
    manuscript = (REPO_ROOT / "docs" / "manuscript_draft.md").read_text(encoding="utf-8")

    if not shap_outputs:
        assert "Formal SHAP results are not currently present" in manuscript
        assert "does not report SHAP rankings" in manuscript
