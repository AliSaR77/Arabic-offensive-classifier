from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "hidden_meaning_complete"
FIG = OUT / "figures"

names = {
    "كلب": "Kalb", "خنزير": "Khinzir", "عبد": "Abd",
    "خال": "Khal", "خيار": "Khiyar", "منحرف": "Munharif",
    "خنازير": "Khanazir", "وسخ": "Wasakh",
}
words = list(names)
evidence = pd.read_csv(OUT / "selected_word_sentence_evidence.csv")
metrics = pd.read_csv(OUT / "selected_word_metrics.csv")
colors = {"NOT": "#2a9d8f", "OFF": "#d1495b"}

fig, axes = plt.subplots(len(words), 2, figsize=(13, 4 * len(words)), constrained_layout=True)
for r, word in enumerate(words):
    group = evidence[evidence.word == word]
    for c, (x, y, title) in enumerate([
        ("original_pca_x", "original_pca_y", "Original MARBERTv2"),
        ("finetuned_pca_x", "finetuned_pca_y", "Fine-tuned Experiment 5"),
    ]):
        ax = axes[r, c]
        for label in ["NOT", "OFF"]:
            part = group[group.gold_label == label]
            ax.scatter(part[x], part[y], s=18, alpha=0.72, c=colors[label], label=label)
        ax.set_title(f"{names[word]} — {title}", fontsize=11, fontweight="bold")
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.grid(alpha=0.18)
        if r == 0:
            ax.legend(frameon=False)
fig.suptitle("Contextual token representations before and after fine-tuning", fontsize=16, fontweight="bold")
fig.savefig(FIG / "selected_words_original_vs_finetuned_pca.png", dpi=180, bbox_inches="tight")
plt.close(fig)

ordered = metrics.sort_values("silhouette_change")
fig, ax = plt.subplots(figsize=(11, 6))
y = np.arange(len(ordered))
ax.barh(y, ordered.original_silhouette, color="#a8b8c8", label="Original")
ax.barh(y, ordered.experiment5_silhouette, left=ordered.original_silhouette, color="#1d4e79", alpha=0.88, label="Fine-tuned increment")
ax.set_yticks(y, ordered.token_text.map(names))
ax.set_xlabel("Silhouette score")
ax.set_title("Context separation for selected words")
ax.grid(axis="x", alpha=0.2)
ax.legend(frameon=False)
fig.savefig(FIG / "selected_words_silhouette_comparison.png", dpi=200, bbox_inches="tight")
plt.close(fig)
