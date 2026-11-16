from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LABELS = ["NOT", "OFF"]


def evaluate_predictions(frame: pd.DataFrame, model_name: str, split_name: str) -> dict:
    y_true = frame["true_label"].astype(str)
    y_pred = frame["predicted_label"].astype(str)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
    result = {
        "model": model_name,
        "split": split_name,
        "rows": int(len(frame)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "not_precision": float(precision[0]),
        "not_recall": float(recall[0]),
        "not_f1": float(f1[0]),
        "off_precision": float(precision[1]),
        "off_recall": float(recall[1]),
        "off_f1": float(f1[1]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if "offense_type" in frame.columns:
        for group in ["Direct Offensive", "Indirect Offensive", "Not Offensive"]:
            part = frame[frame["offense_type"] == group]
            if len(part):
                result[f"{group.lower().replace(' ', '_')}_rows"] = int(len(part))
                result[f"{group.lower().replace(' ', '_')}_correct_rate"] = float(
                    (part["true_label"] == part["predicted_label"]).mean()
                )
        direct = frame[frame["offense_type"] == "Direct Offensive"]
        indirect = frame[frame["offense_type"] == "Indirect Offensive"]
        if len(direct) and len(indirect):
            direct_fnr = float((direct["predicted_label"] == "NOT").mean())
            indirect_fnr = float((indirect["predicted_label"] == "NOT").mean())
            result["direct_fnr"] = direct_fnr
            result["indirect_fnr"] = indirect_fnr
            result["fnr_gap_indirect_minus_direct"] = indirect_fnr - direct_fnr
    return result


def save_run(frame: pd.DataFrame, metrics: dict, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / f"{stem}_predictions.csv", index=False, encoding="utf-8-sig")
    (output_dir / f"{stem}_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def bootstrap_metric_ci(frame: pd.DataFrame, metric: str = "macro_f1", n_boot: int = 2000,
                        seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    scores = []
    n = len(frame)
    for _ in range(n_boot):
        sample = frame.iloc[rng.integers(0, n, n)]
        if metric == "accuracy":
            score = accuracy_score(sample.true_label, sample.predicted_label)
        else:
            score = f1_score(sample.true_label, sample.predicted_label,
                             labels=LABELS, average="macro", zero_division=0)
        scores.append(score)
    point = accuracy_score(frame.true_label, frame.predicted_label) if metric == "accuracy" else f1_score(
        frame.true_label, frame.predicted_label, labels=LABELS, average="macro", zero_division=0
    )
    return float(point), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
