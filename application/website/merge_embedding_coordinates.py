"""Merge a verified occurrence-level PCA export into word-trace evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COORDINATES = [
    "original_pca_x",
    "original_pca_y",
    "finetuned_pca_x",
    "finetuned_pca_y",
    "token_occurrence_index",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    evidence = pd.read_csv(args.evidence, dtype=str, keep_default_na=False)
    coordinates = pd.read_csv(args.coordinates, dtype=str, keep_default_na=False)
    required = {"evidence_id", *COORDINATES}
    missing = required - set(coordinates.columns)
    if missing:
        raise ValueError(f"Coordinate export is missing: {sorted(missing)}")
    if coordinates["evidence_id"].duplicated().any():
        raise ValueError("Coordinate export contains duplicate evidence_id values.")
    unknown = set(coordinates["evidence_id"]) - set(evidence["evidence_id"])
    if unknown:
        raise ValueError(f"Coordinate export contains {len(unknown)} unknown evidence IDs.")

    update = coordinates.set_index("evidence_id")[COORDINATES]
    merged = evidence.set_index("evidence_id")
    for column in COORDINATES:
        merged.loc[update.index, column] = update[column]
    target = args.output or args.evidence
    merged.reset_index().to_csv(target, index=False, encoding="utf-8-sig")
    print(f"Merged coordinates for {len(update):,} evidence rows into {target}")


if __name__ == "__main__":
    main()
