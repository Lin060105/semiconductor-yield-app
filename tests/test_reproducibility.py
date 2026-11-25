import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from experiments.data_integrity import DataIntegrityError, verify_raw_data_from_config
from experiments.output_validation import OutputValidationError, validate_output_directory
from experiments.reproducibility import assert_supported_python, start_run


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_formal_config():
    with (REPO_ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_formal_python_minor_is_fixed_to_39():
    assert (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.9"
    assert_supported_python(SimpleNamespace(major=3, minor=9))
    with pytest.raises(RuntimeError, match="CPython 3.9"):
        assert_supported_python(SimpleNamespace(major=3, minor=10))


def test_formal_config_verifies_both_raw_secom_hashes():
    records = verify_raw_data_from_config(load_formal_config()["data"], REPO_ROOT)

    assert [record["role"] for record in records] == ["features", "labels"]
    assert all(record["verified"] for record in records)
    assert records[0]["sha256"] == "20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c"
    assert records[1]["sha256"] == "126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03"


def test_raw_hash_verification_rejects_a_changed_expected_hash(tmp_path):
    config = load_formal_config()
    metadata_path = REPO_ROOT / config["data"]["metadata_path"]
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    metadata["files"]["labels"]["sha256"] = "0" * 64
    metadata["files"]["labels"]["accepted_variants"] = [
        {"name": "changed", "bytes": 40638, "sha256": "0" * 64}
    ]
    changed_metadata_path = tmp_path / "secom_metadata.yaml"
    changed_metadata_path.write_text(
        yaml.safe_dump(metadata, sort_keys=False),
        encoding="utf-8",
    )
    config["data"]["metadata_path"] = str(changed_metadata_path)

    with pytest.raises(DataIntegrityError, match="labels verification failed"):
        verify_raw_data_from_config(config["data"], REPO_ROOT)


def _write_csv(path, columns):
    path.write_text(",".join(columns) + "\n", encoding="utf-8")


def test_run_provenance_manifest_and_output_schema_round_trip(tmp_path):
    config = load_formal_config()
    output_dir = tmp_path / "nested-output"
    recorder = start_run(
        config,
        REPO_ROOT,
        output_dir,
        protocol="random_stratified_nested_cv_secondary",
        enforce_python=False,
    )
    files = {
        "run_metadata.csv": ["protocol"],
        "inner_selection_trace.csv": ["candidate_id", "outer_fold", "status", "selected"],
        "outer_fold_selections.csv": [
            "candidate_id",
            "evaluation_role",
            "outer_fold",
            "selected_threshold",
        ],
        "outer_test_predictions.csv": [
            "evaluation_role",
            "outer_fold",
            "row_id",
            "y_true",
            "fail_score",
            "y_pred",
        ],
        "outer_test_metrics.csv": [
            "evaluation_role",
            "outer_fold",
            "cost_per_sample",
            "average_precision",
        ],
        "aggregate_metrics.csv": ["evaluation_role", "metric", "mean", "n"],
        "statistical_inference.csv": ["metric", "endpoint_role", "inference_method"],
        "model_strategy_compatibility.csv": ["model_name", "imbalance_strategy", "allowed"],
    }
    for filename, columns in files.items():
        _write_csv(output_dir / filename, columns)
    recorder.complete({"test_fixture": True})

    result = validate_output_directory(
        output_dir,
        expected_protocol="random_stratified_nested_cv_secondary",
    )
    provenance = json.loads((output_dir / "run_provenance.json").read_text(encoding="utf-8"))

    assert result["git_sha"]
    assert len(provenance["raw_data"]) == 2
    assert provenance["packages"]
    assert provenance["system"]["logical_cpu_count"]
    assert provenance["runtime"]["elapsed_seconds"] >= 0

    (output_dir / "aggregate_metrics.csv").write_text("changed\n", encoding="utf-8")
    with pytest.raises(OutputValidationError, match="manifest"):
        validate_output_directory(output_dir)
