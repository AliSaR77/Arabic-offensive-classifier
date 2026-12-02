from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "hidden_meaning_complete"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

review = pd.read_csv(OUT / "human_review_case_studies.csv", keep_default_na=False)
required = {"word", "sentence", "gold_label", "model_prediction", "human_offensiveness_review"}
assert required.issubset(review.columns)
assert review.human_offensiveness_review.isin(["NOT", "OFF"]).all()

labels = ["NOT", "OFF"]
y_true = review.human_offensiveness_review
y_pred = review.model_prediction
cm = confusion_matrix(y_true, y_pred, labels=labels)
tn, fp, fn, tp = cm.ravel()
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, labels=["OFF"], average=None, zero_division=0
)

metrics = {
    "reviewed_examples": int(len(review)),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "off_precision": float(precision[0]),
    "off_recall": float(recall[0]),
    "off_f1": float(f1[0]),
    "true_not": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_off": int(tp),
    "dataset_human_agreement": float((review.gold_label == y_true).mean()),
    "model_human_agreement": float((y_pred == y_true).mean()),
}
(OUT / "human_label_evaluation_metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)

report = pd.DataFrame(classification_report(
    y_true, y_pred, labels=labels, output_dict=True, zero_division=0
)).T.reset_index().rename(columns={"index": "class"})
report.to_csv(OUT / "human_label_classification_report.csv", index=False, encoding="utf-8-sig")

review["model_matches_human"] = y_pred == y_true
review["dataset_matches_human"] = review.gold_label == y_true
review["error_type"] = "Correct"
review.loc[(y_true == "NOT") & (y_pred == "OFF"), "error_type"] = "False positive"
review.loc[(y_true == "OFF") & (y_pred == "NOT"), "error_type"] = "False negative"

per_word = review.groupby("word", sort=False).agg(
    examples=("word", "size"),
    human_not=("human_offensiveness_review", lambda x: int((x == "NOT").sum())),
    human_off=("human_offensiveness_review", lambda x: int((x == "OFF").sum())),
    correct=("model_matches_human", "sum"),
    accuracy=("model_matches_human", "mean"),
    false_positives=("error_type", lambda x: int((x == "False positive").sum())),
    false_negatives=("error_type", lambda x: int((x == "False negative").sum())),
).reset_index()
per_word.to_csv(OUT / "human_label_per_word_results.csv", index=False, encoding="utf-8-sig")

errors = review[~review.model_matches_human].copy()

def likely_reason(row):
    text = str(row.sentence)
    word = str(row.word)
    if "…" in text or text.rstrip().endswith(("URL", "USER")) and len(text) < 55:
        return "Insufficient or truncated context"
    if word == "خال" and "خالعة" in text:
        return "Subword match: target token occurs inside a longer word"
    if row.human_offensiveness_review == "NOT" and row.model_prediction == "OFF":
        if word in {"كلب", "خنزير", "خنازير", "وسخ", "منحرف"}:
            return "Lexical trigger: potentially offensive word used non-offensively"
        return "Contextual meaning or polysemy not resolved"
    if row.human_offensiveness_review == "OFF" and row.model_prediction == "NOT":
        return "Offense depends on broader context, target, or figurative meaning"
    return "Requires qualitative inspection"

errors["provisional_error_reason"] = errors.apply(likely_reason, axis=1)
error_cols = [
    "review_id", "word", "sentence", "gold_label", "model_prediction",
    "human_offensiveness_review", "off_probability", "error_type",
    "provisional_error_reason",
]
errors[error_cols].to_csv(OUT / "model_human_disagreements.csv", index=False, encoding="utf-8-sig")

reason_summary = errors.groupby("provisional_error_reason").size().reset_index(name="cases")
reason_summary = reason_summary.sort_values("cases", ascending=False)
reason_summary.to_csv(OUT / "error_reason_summary.csv", index=False, encoding="utf-8-sig")

# Confusion matrix figure.
fig, ax = plt.subplots(figsize=(6.4, 5.4))
image = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], labels=labels)
ax.set_yticks([0, 1], labels=labels)
ax.set_xlabel("Model prediction")
ax.set_ylabel("Human review")
ax.set_title("Model predictions versus human review")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=18,
                color="white" if cm[i, j] > cm.max() / 2 else "#17324d")
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
fig.savefig(FIG / "human_review_confusion_matrix.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# Per-word agreement figure using transliterations for reliable rendering.
display = {
    "كلب": "Kalb", "خنزير": "Khinzir", "عبد": "Abd", "خال": "Khal",
    "خيار": "Khiyar", "منحرف": "Munharif", "خنازير": "Khanazir", "وسخ": "Wasakh",
}
plot = per_word.sort_values("accuracy")
fig, ax = plt.subplots(figsize=(10, 5.8))
bars = ax.barh(plot.word.map(display), plot.accuracy, color="#24557a")
ax.set_xlim(0, 1)
ax.set_xlabel("Agreement with human review")
ax.set_title("Model agreement by context-dependent word")
ax.grid(axis="x", alpha=0.2)
for bar, value in zip(bars, plot.accuracy):
    ax.text(value + 0.012, bar.get_y() + bar.get_height() / 2, f"{value:.1%}", va="center")
fig.savefig(FIG / "human_review_agreement_by_word.png", dpi=220, bbox_inches="tight")
plt.close(fig)

print(json.dumps(metrics, indent=2))
print("\nPer-word results\n", per_word.to_string(index=False))
print("\nError reasons\n", reason_summary.to_string(index=False))
