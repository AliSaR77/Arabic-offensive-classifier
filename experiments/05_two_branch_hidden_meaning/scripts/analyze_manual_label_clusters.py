from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "hidden_meaning_complete"
FIG = OUT / "figures"
DIM = 768

review = pd.read_csv(OUT / "human_review_case_studies.csv", keep_default_na=False)
total_vectors = (OUT / "experiment5_context_embeddings.float16.dat").stat().st_size // (DIM * 2)
embedding = np.memmap(
    OUT / "experiment5_context_embeddings.float16.dat",
    dtype=np.float16,
    mode="r",
    shape=(total_vectors, DIM),
)

def normalize(v):
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)

def centroid(v):
    c = v.mean(axis=0)
    return c / max(np.linalg.norm(c), 1e-12)

rows = []
for word, group in review.groupby("word", sort=False):
    vectors = normalize(np.asarray(embedding[group.vector_row.astype(int)], dtype=np.float32))
    labels = group.human_offensiveness_review.map({"NOT": 0, "OFF": 1}).to_numpy()
    n_not = int((labels == 0).sum())
    n_off = int((labels == 1).sum())
    enough_two_class = min(n_not, n_off) >= 2

    sil = float(silhouette_score(vectors, labels, metric="cosine")) if enough_two_class else np.nan
    distance = np.nan
    if n_not and n_off:
        distance = float(1 - centroid(vectors[labels == 0]) @ centroid(vectors[labels == 1]))

    loo_correct = 0
    loo_scored = 0
    for i in range(len(group)):
        remaining = np.arange(len(group)) != i
        off = vectors[remaining & (labels == 1)]
        not_ = vectors[remaining & (labels == 0)]
        if len(off) == 0 or len(not_) == 0:
            continue
        score = float(vectors[i] @ centroid(off) - vectors[i] @ centroid(not_))
        pred = int(score >= 0)
        loo_correct += int(pred == labels[i])
        loo_scored += 1

    rows.append({
        "word": word,
        "human_not": n_not,
        "human_off": n_off,
        "manual_label_silhouette_cosine": sil,
        "off_not_centroid_cosine_distance": distance,
        "loo_nearest_centroid_scored": loo_scored,
        "loo_nearest_centroid_accuracy": loo_correct / loo_scored if loo_scored else np.nan,
        "centroid_reliability": "Usable PoC" if min(n_not, n_off) >= 3 else "Insufficient minority examples",
    })

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "manual_label_clusterability.csv", index=False, encoding="utf-8-sig")

names = {
    "كلب": "Kalb", "خنزير": "Khinzir", "عبد": "Abd", "خال": "Khal",
    "خيار": "Khiyar", "منحرف": "Munharif", "خنازير": "Khanazir", "وسخ": "Wasakh",
}
colors = {"NOT": "#2a9d8f", "OFF": "#d1495b"}
words = list(review.word.drop_duplicates())
fig, axes = plt.subplots(2, 4, figsize=(15, 8), constrained_layout=True)
for ax, word in zip(axes.flat, words):
    group = review[review.word == word]
    for label in ["NOT", "OFF"]:
        part = group[group.human_offensiveness_review == label]
        ax.scatter(part.finetuned_pca_x, part.finetuned_pca_y, s=48, alpha=0.82,
                   color=colors[label], label=label, edgecolor="white", linewidth=0.4)
    ax.set_title(names[word], fontweight="bold")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.18)
    if ax is axes.flat[0]:
        ax.legend(frameon=False)
fig.suptitle("Fine-tuned contextual embeddings with manual labels", fontsize=16, fontweight="bold")
fig.savefig(FIG / "manual_label_pca_by_word.png", dpi=220, bbox_inches="tight")
plt.close(fig)

print(metrics.to_string(index=False))
