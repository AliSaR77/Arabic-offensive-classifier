import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np


ARCHIVE = Path(r"C:\Users\Alise\Downloads\mlma_final_results.zip")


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


with zipfile.ZipFile(ARCHIVE) as archive:
    task = "target_attribute"
    marbert = sorted(
        read_csv(archive, f"results/marbertv2_five_tasks/{task}_predictions.csv"),
        key=lambda row: row["row_uid"],
    )
    stsl = sorted(
        read_csv(archive, f"results/arabic_bilstm/STSL__{task}_predictions.csv"),
        key=lambda row: row["row_uid"],
    )
    assert [row["row_uid"] for row in marbert] == [row["row_uid"] for row in stsl]
    y_true = np.array([json.loads(row["true"])[0] for row in marbert])
    pred_a = np.array([json.loads(row["predicted"])[0] for row in marbert])
    pred_b = np.array([json.loads(row["predicted"])[0] for row in stsl])
    labels = sorted(set(y_true) | set(pred_a) | set(pred_b))
    observed = macro_f1(y_true, pred_a, labels) - macro_f1(y_true, pred_b, labels)
    rng = np.random.default_rng(43)
    null_differences = []
    for _ in range(2000):
        swap = rng.random(len(y_true)) < 0.5
        randomized_a = pred_a.copy()
        randomized_b = pred_b.copy()
        randomized_a[swap] = pred_b[swap]
        randomized_b[swap] = pred_a[swap]
        null_differences.append(
            macro_f1(y_true, randomized_a, labels)
            - macro_f1(y_true, randomized_b, labels)
        )
    p_value = (sum(abs(value) >= abs(observed) for value in null_differences) + 1) / 2001
    print("Aligned rows:", len(y_true))
    print("Observed Macro-F1 difference:", round(observed, 6))
    print("Independent p-value:", round(p_value, 6))
    print("Null range:", round(min(null_differences), 6), round(max(null_differences), 6))

    rng = np.random.default_rng(43)
    tuple_differences = []
    for _ in range(2000):
        swap = rng.random(len(y_true)) < 0.5
        randomized_a = pred_a.copy()
        randomized_b = pred_b.copy()
        randomized_a[swap], randomized_b[swap] = pred_b[swap], pred_a[swap]
        tuple_differences.append(
            macro_f1(y_true, randomized_a, labels)
            - macro_f1(y_true, randomized_b, labels)
        )
    tuple_p = (sum(abs(value) >= abs(observed) for value in tuple_differences) + 1) / 2001
    print("Tuple-assignment p-value:", round(tuple_p, 6))

    # Reproduce the notebook's RNG position before target_attribute MARBERTv2 vs STSL.
    rng = np.random.default_rng(43)
    rng.random((6000, 196))  # three directness comparisons
    rng.random((6000, 335))  # three hostility comparisons
    rng.random((2000, 335))  # target_attribute MARBERTv2 vs classical
    advanced_differences = []
    for _ in range(2000):
        swap = rng.random(len(y_true)) < 0.5
        randomized_a = pred_a.copy()
        randomized_b = pred_b.copy()
        randomized_a[swap] = pred_b[swap]
        randomized_b[swap] = pred_a[swap]
        advanced_differences.append(
            macro_f1(y_true, randomized_a, labels)
            - macro_f1(y_true, randomized_b, labels)
        )
    advanced_p = (sum(abs(value) >= abs(observed) for value in advanced_differences) + 1) / 2001
    print("Notebook-RNG-position p-value:", round(advanced_p, 6))
