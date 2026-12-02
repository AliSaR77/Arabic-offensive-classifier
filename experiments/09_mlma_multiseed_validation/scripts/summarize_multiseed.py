import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from mlma_common import ENCODERS, OUTPUTS, RESULTS, TASKS, prepare_workspace


def read_predictions(path):
    frame = pd.read_csv(path, dtype={"HITId": str})
    frame["true_list"] = frame["true"].map(json.loads)
    frame["pred_list"] = frame["predicted"].map(json.loads)
    return frame


def score_frame(task, frame, labels=None):
    if TASKS[task]["multilabel"]:
        if labels is None:
            labels = sorted(
                {
                    label
                    for values in frame["true_list"]
                    for label in values
                }
                | {
                    label
                    for values in frame["pred_list"]
                    for label in values
                }
            )
        encoder = MultiLabelBinarizer(classes=labels)
        encoder.fit([labels])
        truth = encoder.transform(frame["true_list"])
        predicted = encoder.transform(frame["pred_list"])
        fixed = None
    else:
        truth = np.array([values[0] for values in frame["true_list"]])
        predicted = np.array([values[0] for values in frame["pred_list"]])
        fixed = sorted(set(truth))
    return (
        float(f1_score(truth, predicted, labels=fixed, average="macro", zero_division=0)),
        float(f1_score(truth, predicted, labels=fixed, average="micro", zero_division=0)),
    )


def seed42_prediction(model, task):
    if model == "MARBERTv2":
        return RESULTS / "marbertv2_five_tasks" / f"{task}_predictions.csv"
    return RESULTS / "arabic_transformers" / model / f"{task}_predictions.csv"


def main():
    prepare_workspace()
    rows = []
    for model in ENCODERS:
        for task in TASKS:
            path = seed42_prediction(model, task)
            frame = read_predictions(path)
            macro, micro = score_frame(task, frame)
            rows.append(
                {"model": model, "task": task, "seed": 42, "macro_f1": macro, "micro_f1": micro}
            )
            for seed in (43, 44):
                metrics = OUTPUTS / "multiseed" / model / f"seed_{seed}" / f"{task}_metrics.json"
                if not metrics.exists():
                    print("Missing:", metrics)
                    continue
                value = json.loads(metrics.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "model": model,
                        "task": task,
                        "seed": seed,
                        "macro_f1": value["macro_f1"],
                        "micro_f1": value["micro_f1"],
                    }
                )
    scores = pd.DataFrame(rows)
    target = OUTPUTS / "multiseed_summary"
    target.mkdir(parents=True, exist_ok=True)
    scores.to_csv(target / "all_seed_scores.csv", index=False, encoding="utf-8-sig")
    summary = (
        scores.groupby(["task", "model"])
        .agg(
            seeds=("seed", "nunique"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            macro_f1_min=("macro_f1", "min"),
            macro_f1_max=("macro_f1", "max"),
            micro_f1_mean=("micro_f1", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(target / "multiseed_summary.csv", index=False, encoding="utf-8-sig")
    print("Available runs:", len(scores), "of", len(ENCODERS) * len(TASKS) * 3)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
