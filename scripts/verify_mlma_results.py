"""Recompute one paired MLMA comparison from the packaged result archive."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np


def read_csv(archive, name):
    text = archive.read(name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def macro_f1(y_true, y_pred, labels):
    scores = []
    for label in labels:
        tp = sum(a == label and b == label for a, b in zip(y_true, y_pred))
        fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
        fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, help="Path to mlma_final_results.zip")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--permutations", type=int, default=2000)
    args = parser.parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)

    with zipfile.ZipFile(args.archive) as archive:
        task = "target_attribute"
        modern = sorted(read_csv(archive, f"results/marbertv2_five_tasks/{task}_predictions.csv"), key=lambda row: row["row_uid"])
        historical = sorted(read_csv(archive, f"results/arabic_bilstm/STSL__{task}_predictions.csv"), key=lambda row: row["row_uid"])
        assert [row["row_uid"] for row in modern] == [row["row_uid"] for row in historical]
        y_true = np.array([json.loads(row["true"])[0] for row in modern])
        pred_a = np.array([json.loads(row["predicted"])[0] for row in modern])
        pred_b = np.array([json.loads(row["predicted"])[0] for row in historical])

    labels = sorted(set(y_true) | set(pred_a) | set(pred_b))
    observed = macro_f1(y_true, pred_a, labels) - macro_f1(y_true, pred_b, labels)
    rng = np.random.default_rng(args.seed)
    null_differences = []
    for _ in range(args.permutations):
        swap = rng.random(len(y_true)) < 0.5
        randomized_a = pred_a.copy()
        randomized_b = pred_b.copy()
        randomized_a[swap] = pred_b[swap]
        randomized_b[swap] = pred_a[swap]
        null_differences.append(macro_f1(y_true, randomized_a, labels) - macro_f1(y_true, randomized_b, labels))
    p_value = (sum(abs(value) >= abs(observed) for value in null_differences) + 1) / (args.permutations + 1)
    print(f"Aligned rows: {len(y_true)}")
    print(f"Observed Macro-F1 difference: {observed:.6f}")
    print(f"Paired permutation p-value: {p_value:.6f}")


if __name__ == "__main__":
    main()
