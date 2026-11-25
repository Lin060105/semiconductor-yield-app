import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.output_validation import validate_output_directory  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Validate research output schema and checksums.")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--protocol")
    return parser.parse_args()


def main():
    args = parse_args()
    result = validate_output_directory(
        args.results_dir,
        expected_protocol=args.protocol,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
