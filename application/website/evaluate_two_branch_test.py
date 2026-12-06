"""Evaluate the deployable two-branch service on the protected 40 examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import Settings
from model_service import OffensiveLanguageClassifier
from two_branch_service import TwoBranchService


def metrics(frame, prediction_column):
    actual = frame.human_label.eq("OFF")
    predicted = frame[prediction_column].eq("OFF")
    tp = int((actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": (tp + tn) / len(frame),
        "off_precision": precision,
        "off_recall": recall,
        "off_f1": f1,
        "correct": tp + tn,
        "errors": fp + fn,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    test = pd.read_csv(args.test, keep_default_na=False)
    classifier = OffensiveLanguageClassifier(Settings())
    if not classifier.load():
        raise RuntimeError(classifier.reason)
    two_branch = TwoBranchService(classifier.settings.two_branch_artifacts, classifier)
    if not two_branch.ready:
        raise RuntimeError(two_branch.reason)

    rows = []
    for index, row in enumerate(test.itertuples(index=False), start=1):
        result = two_branch.predict(row.sentence, row.word)
        rows.append(
            {
                **row._asdict(),
                "sentence_off_probability": result["sentence_off_probability"],
                "sentence_prediction": result["sentence_prediction"],
                "off_similarity": result["off_similarity"],
                "not_similarity": result["not_similarity"],
                "context_score": result["context_score"],
                "context_prediction": "OFF" if result["context_score"] >= 0 else "NOT",
                "final_off_probability": result["final_off_probability"],
                "final_prediction": result["final_prediction"],
            }
        )
        print(f"Evaluated {index}/{len(test)}: {row.example_id}", flush=True)
    predictions = pd.DataFrame(rows)
    summary = {
        "sentence_branch": metrics(predictions, "sentence_prediction"),
        "context_branch": metrics(predictions, "context_prediction"),
        "combined_model": metrics(predictions, "final_prediction"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        args.output / "two_branch_untouched_predictions.csv", index=False, encoding="utf-8-sig"
    )
    (args.output / "two_branch_untouched_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
