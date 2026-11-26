"""Exploratory analysis E3: run the shuffled-order temporal control for every seed.

For each seed in ``exploratory.placebo_shuffle_seeds`` this sets
``temporal_split.placebo_shuffle_seed`` and writes to ``<results_dir>/seed_NN``,
then calls the unchanged temporal runner. Each run records its own resolved
config, provenance, and manifest. A failed seed is reported and kept in the
summary instead of being dropped (docs/exploratory_analysis_plan.md, section 5).

Usage (from the repository root):
    python scripts/run_exploratory_shuffled_order.py [--config config_temporal_shuffled_order.yaml]
"""

import argparse
import copy
import sys
import traceback
from pathlib import Path

import matplotlib

# Many runs share one process here. With the default Tk backend on Windows the
# first batch crashed at seed 11 ("Tcl_AsyncDelete: async handler deleted by the
# wrong thread"); the non-interactive Agg backend only writes files and has no
# GUI thread. Set it before experiments imports pyplot.
matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.temporal_protocol import load_config, run  # noqa: E402


def seed_config(base_config, seed):
    config = copy.deepcopy(base_config)
    config["temporal_split"]["placebo_shuffle_seed"] = int(seed)
    base_dir = base_config["outputs"]["results_dir"].rstrip("/")
    config["outputs"]["results_dir"] = f"{base_dir}/seed_{int(seed):02d}"
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="E3 shuffled-order temporal control.")
    parser.add_argument("--config", default=str(REPO_ROOT / "config_temporal_shuffled_order.yaml"))
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Run only these seeds (each must be listed in the config), e.g. to finish an interrupted batch.",
    )
    args = parser.parse_args(argv)
    base_config = load_config(args.config)
    seeds = base_config["exploratory"]["placebo_shuffle_seeds"]
    if args.seeds:
        unknown = sorted(set(args.seeds) - set(seeds))
        if unknown:
            raise SystemExit(f"Seeds not in the pre-specified list: {unknown}")
        seeds = [seed for seed in seeds if seed in set(args.seeds)]
    failures = []
    for seed in seeds:
        print(f"[E3 seed {seed}] starting")
        try:
            run(seed_config(base_config, seed))
        except Exception:  # keep going; every failure is reported below
            failures.append(seed)
            print(f"[E3 seed {seed}] FAILED")
            traceback.print_exc()
    print(f"E3 finished: {len(seeds) - len(failures)} of {len(seeds)} seeds succeeded.")
    if failures:
        print(f"Failed seeds: {failures}")
        sys.exit(1)


if __name__ == "__main__":
    main()
