from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "hidden_meaning_complete"
FIG = OUT / "figures"
WEB = ROOT / "github_ready_corrected" / "website" / "research_data"
WEB.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(OUT / "selected_word_sentence_evidence.csv")
display_names = {
    "كلب": "Kalb", "خنزير": "Khinzir", "عبد": "Abd",
    "خال": "Khal", "خيار": "Khiyar", "منحرف": "Munharif",
    "خنازير": "Khanazir", "وسخ": "Wasakh",
}
d["error_type"] = "correct"
d.loc[(d.gold_label == "NOT") & (d.model_prediction == "OFF"), "error_type"] = "false_positive"
d.loc[(d.gold_label == "OFF") & (d.model_prediction == "NOT"), "error_type"] = "false_negative"

summary = (
    d.groupby("word", sort=False)
    .agg(
        occurrences=("word", "size"),
        offensive_examples=("gold_label", lambda x: int((x == "OFF").sum())),
        non_offensive_examples=("gold_label", lambda x: int((x == "NOT").sum())),
        accuracy=("prediction_correct", "mean"),
        false_positives=("error_type", lambda x: int((x == "false_positive").sum())),
        false_negatives=("error_type", lambda x: int((x == "false_negative").sum())),
        mean_off_probability=("off_probability", "mean"),
    )
    .reset_index()
)
metrics = pd.read_csv(OUT / "selected_word_metrics.csv")
summary = summary.merge(
    metrics[["token_text", "original_silhouette", "experiment5_silhouette", "silhouette_change", "original_ari", "experiment5_ari", "ari_change"]],
    left_on="word", right_on="token_text", how="left"
).drop(columns="token_text")
summary.to_csv(OUT / "selected_word_error_summary.csv", index=False, encoding="utf-8-sig")

directness = d[d.offense_type.fillna("").ne("")].groupby("offense_type").agg(
    examples=("word", "size"),
    accuracy=("prediction_correct", "mean"),
    mean_off_probability=("off_probability", "mean"),
    predicted_off=("model_prediction", lambda x: int((x == "OFF").sum())),
    predicted_not=("model_prediction", lambda x: int((x == "NOT").sum())),
).reset_index()
directness.to_csv(OUT / "direct_indirect_selected_word_results.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(11, 6))
plot = summary.sort_values("accuracy")
bars = ax.barh(plot.word.map(display_names), plot.accuracy, color=np.where(plot.accuracy < 0.85, "#d1495b", "#2a9d8f"))
ax.set_xlim(0, 1)
ax.set_xlabel("Accuracy on selected token occurrences")
ax.set_title("Model accuracy varies by context-dependent word")
ax.grid(axis="x", alpha=0.2)
for bar, value in zip(bars, plot.accuracy):
    ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.1%}", va="center", fontsize=9)
fig.savefig(FIG / "selected_word_model_accuracy.png", dpi=200, bbox_inches="tight")
plt.close(fig)

for name in [
    "selected_word_sentence_evidence.csv",
    "human_review_case_studies.csv",
    "selected_word_error_summary.csv",
    "direct_indirect_selected_word_results.csv",
    "exploratory_minimal_pairs.csv",
    "token_attribution_examples.csv",
    "selected_word_metrics.csv",
]:
    shutil.copy2(OUT / name, WEB / f"complete_{name}")

print(summary.to_string(index=False))
print("\nDirectness subset\n", directness.to_string(index=False))
