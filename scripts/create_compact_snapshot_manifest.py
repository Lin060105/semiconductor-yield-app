import argparse
import json
import sys
from datetime import date
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.data_integrity import sha256_file  # noqa: E402


V2_COMPACT_FILES = [
    "dataset_summary.csv",
    "dataset_splits.csv",
    "experiment_status.csv",
    "experiment_results.csv",
    "best_model_summary.csv",
    "metric_ci_summary.csv",
    "paired_comparisons.csv",
    "ablation_results.csv",
    "cost_sensitivity.csv",
    "calibration_summary.csv",
    "paper_results_summary.md",
    "run_metadata.csv",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Build the compact research_v2 snapshot manifest.")
    parser.add_argument("--stdout", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = REPO_ROOT / "results" / "research_v2"
    missing = [name for name in V2_COMPACT_FILES if not (results_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot build compact v2 manifest; missing: {missing}")
    records = []
    for name in V2_COMPACT_FILES:
        path = results_dir / name
        records.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": 1,
        "snapshot": "research_v2_existing_compact",
        "generated_on": date.today().isoformat(),
        "algorithm": "sha256",
        "historical_run_provenance_available": False,
        "files": records,
    }
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.stdout:
        print(payload, end="")
        return
    output = results_dir / "compact_snapshot_manifest.json"
    output.write_text(payload, encoding="utf-8")
    print(f"Wrote {output} with {len(records)} checksums.")


if __name__ == "__main__":
    main()
