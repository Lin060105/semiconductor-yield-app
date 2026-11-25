import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.data_integrity import verify_raw_data_from_config  # noqa: E402


def main():
    with (REPO_ROOT / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    records = verify_raw_data_from_config(config["data"], REPO_ROOT)
    for record in records:
        print(
            f"verified {record['path']} ({record['variant']}): {record['bytes']} bytes, "
            f"sha256={record['sha256']}"
        )


if __name__ == "__main__":
    main()
