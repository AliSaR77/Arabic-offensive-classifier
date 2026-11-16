from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from evaluation import evaluate_predictions, save_run

ROOT = Path(__file__).resolve().parent


def models():
    vectorizer = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=150000,
                      sublinear_tf=True, strip_accents=None, dtype=np.float32)
    return {
        "tfidf_logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(**vectorizer)),
            ("classifier", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                                               random_state=42, solver="liblinear")),
        ]),
        "tfidf_linear_svm": Pipeline([
            ("tfidf", TfidfVectorizer(**vectorizer)),
            ("classifier", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
        ]),
    }


def main():
    train = pd.read_csv(ROOT / "manifests/train.csv")
    tests = {
        "internal_test": pd.read_csv(ROOT / "manifests/internal_test.csv").rename(columns={"binary": "true_label"}),
        "mlma_full": pd.read_csv(ROOT / "manifests/mlma_full.csv"),
        "shared_eval_900": pd.read_csv(ROOT / "manifests/shared_eval_900.csv"),
    }
    all_metrics = []
    for model_name, model in models().items():
        print("Training", model_name, flush=True)
        model.fit(train.tweet_model.astype(str), train.binary.astype(str))
        for split_name, test in tests.items():
            result = test.copy()
            result["predicted_label"] = model.predict(result.tweet_model.astype(str))
            metrics = evaluate_predictions(result, model_name, split_name)
            save_run(result, metrics, ROOT / "outputs", f"{model_name}__{split_name}")
            all_metrics.append(metrics)
            print(model_name, split_name, "Macro F1", round(metrics["macro_f1"], 4))
    pd.DataFrame(all_metrics).to_csv(ROOT / "outputs/classical_summary.csv", index=False, encoding="utf-8-sig")
    (ROOT / "outputs/classical_config.json").write_text(json.dumps({
        "random_seed": 42, "training_rows": len(train), "features": "character boundary n-grams 3-5",
        "min_df": 2, "max_features": 150000, "sublinear_tf": True,
        "class_weight": "balanced", "logistic_C": 1.0, "svm_C": 1.0,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
