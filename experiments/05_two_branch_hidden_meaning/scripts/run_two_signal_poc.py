from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "hidden_meaning_complete"
FIG = OUT / "figures"
DIM = 768

review = pd.read_csv(OUT / "human_review_case_studies.csv", keep_default_na=False)
emb_path = OUT / "experiment5_context_embeddings.float16.dat"
evidence_meta = pd.read_csv(OUT / "selected_word_sentence_evidence.csv", usecols=["vector_row"])
total_vectors = emb_path.stat().st_size // (DIM * 2)
embeddings = np.memmap(emb_path, dtype=np.float16, mode="r", shape=(total_vectors, DIM))

# A word needs at least three manually reviewed examples in each class for the
# three-fold leakage-safe experiment. The other words remain qualitative cases.
counts = pd.crosstab(review.word, review.human_offensiveness_review)
eligible_words = counts[(counts.get("NOT", 0) >= 3) & (counts.get("OFF", 0) >= 3)].index.tolist()
data = review[review.word.isin(eligible_words)].copy().reset_index(drop=True)
assert len(data) > 0

data["y"] = data.human_offensiveness_review.map({"NOT": 0, "OFF": 1}).astype(int)
data["sentence_probability"] = pd.to_numeric(data.off_probability)
data["sentence_logit"] = np.log(
    np.clip(data.sentence_probability, 1e-6, 1 - 1e-6)
    / np.clip(1 - data.sentence_probability, 1e-6, 1 - 1e-6)
)

# Deterministic stratified folds within every word and human label.
data["fold"] = -1
for (_, _), group in data.groupby(["word", "y"], sort=True):
    ordered = group.sort_values("review_id")
    data.loc[ordered.index, "fold"] = np.arange(len(ordered)) % 3
assert (data.fold >= 0).all()

def normalize_rows(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)

def centroid(vectors):
    value = vectors.mean(axis=0)
    return value / max(np.linalg.norm(value), 1e-12)

vectors = np.asarray(embeddings[data.vector_row.astype(int).to_numpy()], dtype=np.float32)
vectors = normalize_rows(vectors)

oof_rows = []
for fold in range(3):
    train_idx = np.flatnonzero(data.fold.to_numpy() != fold)
    valid_idx = np.flatnonzero(data.fold.to_numpy() == fold)

    # Build leakage-safe training context scores: each training example is
    # excluded from both centroid calculations used to score itself.
    train_scores = []
    valid_scores = []
    for idx in train_idx:
        row = data.iloc[idx]
        same_word = train_idx[data.iloc[train_idx].word.to_numpy() == row.word]
        off_members = same_word[data.iloc[same_word].y.to_numpy() == 1]
        not_members = same_word[data.iloc[same_word].y.to_numpy() == 0]
        off_members = off_members[off_members != idx]
        not_members = not_members[not_members != idx]
        assert len(off_members) >= 1 and len(not_members) >= 1
        c_off = centroid(vectors[off_members])
        c_not = centroid(vectors[not_members])
        train_scores.append(float(vectors[idx] @ c_off - vectors[idx] @ c_not))

    for idx in valid_idx:
        row = data.iloc[idx]
        same_word = train_idx[data.iloc[train_idx].word.to_numpy() == row.word]
        off_members = same_word[data.iloc[same_word].y.to_numpy() == 1]
        not_members = same_word[data.iloc[same_word].y.to_numpy() == 0]
        assert len(off_members) >= 1 and len(not_members) >= 1
        c_off = centroid(vectors[off_members])
        c_not = centroid(vectors[not_members])
        valid_scores.append(float(vectors[idx] @ c_off - vectors[idx] @ c_not))

    x_train = np.column_stack([
        data.iloc[train_idx].sentence_logit.to_numpy(),
        np.asarray(train_scores),
    ])
    y_train = data.iloc[train_idx].y.to_numpy()
    x_valid = np.column_stack([
        data.iloc[valid_idx].sentence_logit.to_numpy(),
        np.asarray(valid_scores),
    ])

    fusion = make_pipeline(
        StandardScaler(),
        # The eligible PoC sample is already almost balanced (29 NOT / 31 OFF),
        # so class weighting would over-correct a small dataset. Stronger L2
        # regularization limits the two-feature fusion layer's variance.
        LogisticRegression(C=0.1, class_weight=None, random_state=42, max_iter=2000),
    )
    fusion.fit(x_train, y_train)
    fusion_probability = fusion.predict_proba(x_valid)[:, 1]

    for local, idx in enumerate(valid_idx):
        oof_rows.append({
            "review_id": data.iloc[idx].review_id,
            "word": data.iloc[idx].word,
            "human_label": data.iloc[idx].human_offensiveness_review,
            "y": int(data.iloc[idx].y),
            "sentence_off_probability": float(data.iloc[idx].sentence_probability),
            "context_offensiveness_score": float(valid_scores[local]),
            "fusion_off_probability": float(fusion_probability[local]),
            "sentence_prediction": int(data.iloc[idx].sentence_probability >= 0.5),
            "context_prediction": int(valid_scores[local] >= 0.0),
            "fusion_prediction": int(fusion_probability[local] >= 0.5),
            "fold": fold,
        })

oof = pd.DataFrame(oof_rows).sort_values("review_id").reset_index(drop=True)
assert len(oof) == len(data)
oof.to_csv(OUT / "two_signal_poc_oof_predictions.csv", index=False, encoding="utf-8-sig")

def evaluate(name, prediction):
    y = oof.y.to_numpy()
    p = oof[prediction].to_numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p, labels=[1], average=None, zero_division=0
    )
    cm = confusion_matrix(y, p, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "model": name,
        "examples": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "off_precision": float(precision[0]),
        "off_recall": float(recall[0]),
        "off_f1": float(f1[0]),
        "true_not": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_off": int(tp),
    }

results = pd.DataFrame([
    evaluate("Sentence classifier", "sentence_prediction"),
    evaluate("Context centroid", "context_prediction"),
    evaluate("Fusion layer", "fusion_prediction"),
])
results.to_csv(OUT / "two_signal_poc_results.csv", index=False, encoding="utf-8-sig")

per_word = []
for word, group in oof.groupby("word", sort=False):
    for model, column in [
        ("Sentence classifier", "sentence_prediction"),
        ("Context centroid", "context_prediction"),
        ("Fusion layer", "fusion_prediction"),
    ]:
        per_word.append({
            "word": word,
            "model": model,
            "examples": len(group),
            "accuracy": float((group[column] == group.y).mean()),
        })
pd.DataFrame(per_word).to_csv(OUT / "two_signal_poc_per_word.csv", index=False, encoding="utf-8-sig")

manifest = {
    "status": "proof_of_concept",
    "eligible_words": eligible_words,
    "excluded_words": sorted(set(review.word) - set(eligible_words)),
    "evaluation": "Three-fold word-and-label-stratified out-of-fold evaluation",
    "centroid_rule": "Validation centroids use training-fold vectors only; training scores exclude the scored row",
    "embedding_space": "Fine-tuned Experiment 5 contextual token vectors, 768 dimensions",
    "fusion_features": ["sentence classifier logit", "OFF cosine similarity minus NOT cosine similarity"],
    "fusion_model": "Standardized L2 logistic regression, C=0.1, no class weighting",
    "warning": "Small selected sample; results are feasibility evidence, not final generalization performance.",
}
(OUT / "two_signal_poc_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)

fig, ax = plt.subplots(figsize=(9, 5.6))
x = np.arange(len(results))
width = 0.24
for offset, metric, label, color in [
    (-width, "accuracy", "Accuracy", "#24557a"),
    (0, "off_precision", "OFF precision", "#2a9d8f"),
    (width, "off_recall", "OFF recall", "#d1495b"),
]:
    bars = ax.bar(x + offset, results[metric], width, label=label, color=color)
    for bar, value in zip(bars, results[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, value + 0.015, f"{value:.1%}", ha="center", fontsize=9)
ax.set_xticks(x, results.model)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score")
ax.set_title("Two-signal proof of concept (out-of-fold)")
ax.legend(frameon=False, ncol=3, loc="upper center")
ax.grid(axis="y", alpha=0.2)
fig.savefig(FIG / "two_signal_poc_comparison.png", dpi=220, bbox_inches="tight")
plt.close(fig)

print(results.to_string(index=False))
print(json.dumps(manifest, ensure_ascii=True, indent=2))
