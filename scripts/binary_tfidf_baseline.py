"""Train the measured TF-IDF baseline on the frozen seed-42 corpus split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


SEED = 42
LABEL_TO_ID = {"NOT": 0, "OFF": 1}
FEATURE_COLUMNS = [
    "source",
    "source_id",
    "tweet_model",
    "original_label",
    "binary",
    "offense_type",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Unified corpus XLSX file")
    parser.add_argument("output", type=Path, help="Destination JSON metrics file")
    return parser.parse_args()


def labels(frame: pd.DataFrame) -> np.ndarray:
    return frame["binary"].map(LABEL_TO_ID).astype(int).to_numpy()


def load_corpus(workbook: Path) -> pd.DataFrame:
    training = pd.read_excel(workbook, sheet_name="Training_Master", dtype=str)
    external = pd.read_excel(workbook, sheet_name="MLMA_External_Test", dtype=str)
    training.columns = training.columns.str.strip()
    external.columns = external.columns.str.strip()

    training = training.copy()
    training["source"] = training["source"].astype(str).str.strip()
    training["offense_type"] = "Unavailable"

    external = external.copy()
    external["source"] = "MLMA"

    corpus = pd.concat(
        [training[FEATURE_COLUMNS], external[FEATURE_COLUMNS]], ignore_index=True
    )
    corpus["tweet_model"] = corpus["tweet_model"].fillna("").astype(str).str.strip()
    corpus["binary"] = corpus["binary"].astype(str).str.strip().str.upper()
    corpus["offense_type"] = (
        corpus["offense_type"].fillna("Unavailable").astype(str).str.strip()
    )
    corpus["stratify_key"] = (
        corpus["source"] + "__" + corpus["binary"] + "__" + corpus["offense_type"]
    )
    return corpus


def split_corpus(corpus: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, temporary = train_test_split(
        corpus,
        test_size=0.20,
        random_state=SEED,
        stratify=corpus["stratify_key"],
    )
    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=SEED,
        stratify=temporary["stratify_key"],
    )
    return train, validation, test


def main() -> int:
    args = parse_args()
    corpus = load_corpus(args.workbook)
    train, validation, test = split_corpus(corpus)
    print(
        f"rows: corpus={len(corpus)}, train={len(train)}, "
        f"val={len(validation)}, test={len(test)}"
    )

    word_vectorizer = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )
    character_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=3,
        sublinear_tf=True,
        max_features=300_000,
    )

    x_train = hstack(
        [
            word_vectorizer.fit_transform(train["tweet_model"]),
            character_vectorizer.fit_transform(train["tweet_model"]),
        ]
    ).tocsr()

    def transform(frame: pd.DataFrame):
        return hstack(
            [
                word_vectorizer.transform(frame["tweet_model"]),
                character_vectorizer.transform(frame["tweet_model"]),
            ]
        ).tocsr()

    x_validation = transform(validation)
    x_test = transform(test)

    best: tuple[float, float, LogisticRegression] | None = None
    for regularization in (0.5, 1, 2, 5, 10):
        model = LogisticRegression(
            C=regularization,
            max_iter=2_000,
            class_weight="balanced",
            solver="liblinear",
        ).fit(x_train, labels(train))
        score = f1_score(
            labels(validation), model.predict(x_validation), average="macro"
        )
        print(f"C={regularization}: validation Macro F1={score:.4f}")
        if best is None or score > best[0]:
            best = (score, regularization, model)

    assert best is not None
    validation_score, regularization, model = best
    predicted = model.predict(x_test)
    true = labels(test)
    _, _, class_f1, _ = precision_recall_fscore_support(
        true, predicted, labels=[0, 1]
    )
    mlma_mask = test["source"].eq("MLMA").to_numpy()

    metrics = {
        "C": regularization,
        "val_macro_f1": round(validation_score, 4),
        "test_rows": len(test),
        "accuracy": round(accuracy_score(true, predicted), 4),
        "macro_f1": round(f1_score(true, predicted, average="macro"), 4),
        "not_f1": round(float(class_f1[0]), 4),
        "off_f1": round(float(class_f1[1]), 4),
        "mlma_rows": int(mlma_mask.sum()),
        "mlma_macro_f1": round(
            f1_score(true[mlma_mask], predicted[mlma_mask], average="macro"), 4
        ),
        "mlma_acc": round(accuracy_score(true[mlma_mask], predicted[mlma_mask]), 4),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
