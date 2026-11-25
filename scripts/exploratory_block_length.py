"""Exploratory analysis E4: bootstrap block-length sensitivity.

Reads the frozen temporal primary predictions, re-runs the existing temporal
inference (``temporal_statistical_inference_rows``) once per configured block
length, and writes the rows to a new exploratory directory with provenance and
a checksum manifest. The source directory is only read; no model is trained.
Specification: docs/exploratory_analysis_plan.md (E4).

Usage (from the repository root):
    python scripts/exploratory_block_length.py [--config config_exploratory_block_length.yaml]
"""

import argparse
import copy
import math
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.reproducibility import start_run  # noqa: E402
from experiments.temporal_protocol import temporal_statistical_inference_rows  # noqa: E402

PROTOCOL = "exploratory_block_length_sensitivity"
OUTPUT_FILE = "block_length_sensitivity.csv"
COMPARED_COLUMNS = ["effect_estimate", "ci_lower", "ci_upper", "raw_p_value", "adjusted_p_value"]


def block_length_rows(source_config, predictions, block_lengths):
    """Run the temporal inference once per block length; nothing else changes."""
    rows = []
    for block_length in block_lengths:
        config = copy.deepcopy(source_config)
        config["reporting"]["inference"]["block_length"] = int(block_length)
        for row in temporal_statistical_inference_rows(config, predictions):
            rows.append({"block_length": int(block_length), **row})
    return rows


def _abs_difference(left, right):
    left, right = float(left), float(right)
    if math.isnan(left) and math.isnan(right):
        return 0.0
    if math.isnan(left) or math.isnan(right):
        return float("inf")
    return abs(left - right)


def max_difference_from_reference(rows, reference, block_length):
    """Largest absolute difference per metric between our rows and a reference table."""
    ours = pd.DataFrame(rows)
    ours = ours[ours["block_length"] == int(block_length)].set_index("metric")
    reference = reference.set_index("metric")
    differences = {}
    for metric in reference.index:
        differences[metric] = max(
            _abs_difference(ours.loc[metric, column], reference.loc[metric, column])
            for column in COMPARED_COLUMNS
        )
    return differences


def _output_dir(config):
    path = (REPO_ROOT / config["outputs"]["results_dir"]).resolve()
    allowed_root = (REPO_ROOT / "results" / "research_v3").resolve()
    path.relative_to(allowed_root)  # raises ValueError outside results/research_v3
    if (path / OUTPUT_FILE).exists():
        raise FileExistsError(f"Refusing to overwrite an existing run in {path}.")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="E4 bootstrap block-length sensitivity.")
    parser.add_argument("--config", default=str(REPO_ROOT / "config_exploratory_block_length.yaml"))
    args = parser.parse_args(argv)
    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    source_dir = REPO_ROOT / config["source"]["results_dir"]
    with (source_dir / "resolved_config.yaml").open("r", encoding="utf-8") as handle:
        source_config = yaml.safe_load(handle)
    results_dir = _output_dir(config)
    run_config = {
        **config,
        # Recorded so the resolved config shows exactly what was reused.
        "data": source_config["data"],
        "source_reporting": source_config["reporting"],
    }
    recorder = start_run(run_config, REPO_ROOT, results_dir, protocol=PROTOCOL)

    predictions = pd.read_csv(source_dir / "temporal_test_predictions.csv").to_dict("records")
    rows = block_length_rows(source_config, predictions, config["block_lengths"])
    pd.DataFrame(rows).to_csv(results_dir / OUTPUT_FILE, index=False)

    configured = int(source_config["reporting"]["inference"]["block_length"])
    reference = pd.read_csv(source_dir / "statistical_inference.csv")
    differences = max_difference_from_reference(rows, reference, configured)
    metadata = {
        "protocol": PROTOCOL,
        "protocol_version": config["project"]["protocol_version"],
        "analysis_class": config["project"]["analysis_class"],
        "git_sha": recorder.git["sha"],
        "git_dirty": recorder.git["dirty"],
        "config_sha256": recorder.config_sha256,
        "source_results_dir": config["source"]["results_dir"],
        "block_lengths": " ".join(str(value) for value in config["block_lengths"]),
        "configured_block_length": configured,
        **{f"max_abs_diff_vs_source_{metric}": value for metric, value in differences.items()},
    }
    pd.DataFrame([metadata]).to_csv(results_dir / "run_metadata.csv", index=False)
    recorder.complete(metadata)
    for metric, value in differences.items():
        print(f"block_length={configured} vs source {metric}: max |diff| = {value:.3g}")
    print(f"E4 completed. Artifacts saved to {results_dir}.")


if __name__ == "__main__":
    main()
