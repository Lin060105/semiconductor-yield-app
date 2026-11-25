"""Compare two research output directories file by file (read-only).

Used for the clean-tag reruns: every CSV is compared for columns, row
count, and values; other files are compared by SHA-256. Numeric columns
report the largest absolute difference, so tiny floating-point drift is
visible instead of hidden. Nothing is written; the report goes to stdout.

Usage:
    python scripts/compare_result_dirs.py <reference_dir> <candidate_dir>
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_csv(reference_path, candidate_path):
    """Return a one-line verdict and a list of per-column differences."""
    reference = pd.read_csv(reference_path)
    candidate = pd.read_csv(candidate_path)
    notes = []
    if list(reference.columns) != list(candidate.columns):
        missing = sorted(set(reference.columns) - set(candidate.columns))
        extra = sorted(set(candidate.columns) - set(reference.columns))
        notes.append(f"columns differ (missing={missing}, extra={extra})")
    if len(reference) != len(candidate):
        notes.append(f"row count {len(reference)} vs {len(candidate)}")
        return "DIFFERENT", notes
    for column in [c for c in reference.columns if c in candidate.columns]:
        left = reference[column]
        right = candidate[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            a = left.to_numpy(dtype=float)
            b = right.to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            if (np.isnan(a) != np.isnan(b)).any():
                notes.append(f"{column}: NaN pattern differs")
                continue
            # Equal values (including inf == inf) count as no difference; a plain
            # subtraction would turn inf - inf into NaN and hide other rows.
            with np.errstate(invalid="ignore"):
                diff = np.where(both_nan | (a == b), 0.0, np.abs(a - b))
            if diff.max(initial=0.0) > 0.0:
                notes.append(
                    f"{column}: {int((diff > 0).sum())} rows differ, max |diff| = {diff.max():.3g}"
                )
        else:
            changed = ~(left.astype(str) == right.astype(str))
            if changed.any():
                first = int(np.flatnonzero(changed.to_numpy())[0])
                notes.append(
                    f"{column}: {int(changed.sum())} rows differ "
                    f"(first: {left.iloc[first]!r} vs {right.iloc[first]!r})"
                )
    return ("IDENTICAL" if not notes else "DIFFERENT"), notes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference_dir")
    parser.add_argument("candidate_dir")
    args = parser.parse_args(argv)
    reference_dir = Path(args.reference_dir)
    candidate_dir = Path(args.candidate_dir)
    names = sorted({p.name for p in reference_dir.iterdir() if p.is_file()}
                   | {p.name for p in candidate_dir.iterdir() if p.is_file()})
    print(f"reference: {reference_dir}")
    print(f"candidate: {candidate_dir}")
    for name in names:
        left = reference_dir / name
        right = candidate_dir / name
        if not left.exists() or not right.exists():
            print(f"- {name}: only in {'candidate' if right.exists() else 'reference'}")
            continue
        if file_sha256(left) == file_sha256(right):
            print(f"- {name}: IDENTICAL (bytes)")
            continue
        if name.endswith(".csv"):
            verdict, notes = compare_csv(left, right)
            print(f"- {name}: {verdict} (values)" if verdict == "IDENTICAL" else f"- {name}: {verdict}")
            for note in notes:
                print(f"    {note}")
        else:
            print(f"- {name}: bytes differ")


if __name__ == "__main__":
    main()
