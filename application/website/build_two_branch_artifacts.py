"""Rebuild deployable two-branch artifacts from Experiment 5 reviewed evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    review = pd.read_csv(args.results / "human_review_case_studies.csv", keep_default_na=False)
    review["y"] = review["human_offensiveness_review"].map({"NOT": 0, "OFF": 1})
    counts = pd.crosstab(review["word"], review["human_offensiveness_review"])
    eligible = sorted(
        counts[(counts.get("OFF", 0) >= 3) & (counts.get("NOT", 0) >= 3)].index.tolist()
    )
    data = review[review.word.isin(eligible)].copy().reset_index(drop=True)
    compact = np.load(args.results / "reviewed_context_vectors.npz")
    lookup = dict(zip(compact["review_ids"].astype(str), compact["vectors"].astype(np.float32)))
    vectors = np.stack([lookup[review_id] for review_id in data.review_id.astype(str)])
    vectors = np.stack([unit(vector) for vector in vectors])

    centroids = {}
    for word in eligible:
        indices = np.flatnonzero(data.word.to_numpy() == word)
        labels = data.iloc[indices].y.to_numpy(dtype=int)
        centroids[word] = {
            "OFF": unit(vectors[indices[labels == 1]].mean(axis=0)),
            "NOT": unit(vectors[indices[labels == 0]].mean(axis=0)),
        }

    def leave_one_out_score(index):
        row = data.iloc[index]
        peers = np.flatnonzero((data.word.to_numpy() == row.word) & (np.arange(len(data)) != index))
        labels = data.iloc[peers].y.to_numpy(dtype=int)
        off = unit(vectors[peers[labels == 1]].mean(axis=0))
        not_off = unit(vectors[peers[labels == 0]].mean(axis=0))
        return float(vectors[index] @ off - vectors[index] @ not_off)

    probability = pd.to_numeric(data.off_probability).to_numpy(dtype=float)
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    sentence_logit = np.log(clipped / (1 - clipped))
    context_score = np.asarray([leave_one_out_score(index) for index in range(len(data))])
    features = np.column_stack([sentence_logit, context_score])
    labels = data.y.to_numpy(dtype=int)
    pipeline = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, random_state=42, max_iter=2000)
    ).fit(features, labels)
    scaler = pipeline.named_steps["standardscaler"]
    regression = pipeline.named_steps["logisticregression"]

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "word_centroids.npz",
        **{
            f"{word}__{label}": vector
            for word, pair in centroids.items()
            for label, vector in pair.items()
        },
    )
    fusion = {
        "feature_mean": scaler.mean_.tolist(),
        "feature_scale": scaler.scale_.tolist(),
        "coefficient": regression.coef_[0].tolist(),
        "intercept": float(regression.intercept_[0]),
        "regularization_C": 0.1,
        "decision_threshold": 0.5,
    }
    (args.output / "fusion_parameters.json").write_text(
        json.dumps(fusion, indent=2), encoding="utf-8"
    )
    metadata = {
        "status": "proof_of_concept",
        "eligible_words": eligible,
        "training_examples": int(len(data)),
        "seed": 42,
        "embedding_space": "Fine-tuned Experiment 5 MARBERTv2, 768 dimensions",
        "features": ["sentence_logit", "context_score"],
        "limitation": "Validated only on five words and a 40-sentence constructed test set.",
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    joblib.dump(pipeline, args.output / "fusion_layer_reference.joblib")
    print(f"Saved two-branch artifacts for {len(eligible)} words and {len(data)} examples.")


if __name__ == "__main__":
    main()
