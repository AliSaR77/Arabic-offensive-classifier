from pathlib import Path
import shutil

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DETAILED = ROOT / "outputs" / "hidden_meaning_complete" / "human_review_case_studies.csv"
SIMPLE = ROOT / "outputs" / "hidden_meaning_complete" / "FINAL_SIMPLE_HUMAN_REVIEW.csv"

# Human decisions supplied in chat, in the deterministic sentence order used by
# build_hidden_meaning_complete.py (NOT examples first, then OFF examples).
LABELS = {
    "كلب": ["OFF", "OFF", "NOT", "NOT", "NOT", "OFF", "OFF", "OFF", "OFF", "NOT", "OFF", "OFF"],
    "خنزير": ["OFF", "OFF", "OFF", "NOT", "NOT", "NOT", "OFF", "OFF", "OFF", "OFF", "OFF", "OFF"],
    "عبد": ["NOT", "NOT", "NOT", "NOT", "NOT", "NOT", "OFF", "OFF", "NOT", "OFF", "NOT", "OFF"],
    "خال": ["NOT", "NOT", "NOT", "NOT", "NOT", "NOT", "NOT", "OFF", "NOT", "OFF", "NOT", "NOT"],
    "خيار": ["NOT", "NOT", "NOT", "NOT", "NOT", "NOT", "NOT", "OFF", "NOT", "NOT", "NOT"],
    "منحرف": ["NOT", "NOT", "NOT", "NOT", "OFF", "NOT", "OFF", "OFF", "NOT", "OFF", "OFF", "NOT"],
    "خنازير": ["OFF"] * 12,
    "وسخ": ["NOT", "NOT", "OFF", "OFF", "NOT", "NOT", "NOT", "NOT", "NOT", "OFF", "OFF", "OFF"],
}

frame = pd.read_csv(DETAILED, keep_default_na=False)
assert set(frame.word) == set(LABELS)

frame["human_offensiveness_review"] = ""
frame["reviewer_1"] = "Reviewer A"
frame["review_notes"] = ""

for word, labels in LABELS.items():
    indices = frame.index[frame.word.eq(word)].tolist()
    assert len(indices) == len(labels), (word, len(indices), len(labels))
    frame.loc[indices, "human_offensiveness_review"] = labels

# Preserve the user's semantic review of Khanazir.
khanazir = frame.word.eq("خنازير")
frame.loc[khanazir, "human_context_interpretation"] = "Figurative insult comparing people to pigs; not a literal animal reference."
frame.loc[khanazir, "semantic_sense_review"] = "Figurative insult"
frame.loc[khanazir, "direct_or_indirect_review"] = "Direct"
frame.loc[khanazir, "coded_or_literal_review"] = "Figurative/Metaphorical"

# Preserve the user's reviewed sexual and non-sexual senses of Munharif.
sexual_patterns = ["الصور العارية", "#منحرف", "سكس ", "منحرفة وساقطة"]
munharif = frame.word.eq("منحرف")
sexual = munharif & frame.sentence.apply(
    lambda text: any(pattern in str(text) for pattern in sexual_patterns)
    or str(text).strip() == "منحرفة URL"
)
frame.loc[sexual, "human_context_interpretation"] = "Sexual behaviour, sexualized moral judgment, or sexually explicit content."
frame.loc[sexual, "semantic_sense_review"] = "Sexual"
frame.loc[sexual, "coded_or_literal_review"] = "Context-dependent sexual meaning"

sense_rules = [
    ("الاعمال منحرفة عن اهدافها", "Organizational deviation"),
    ("مليشيات مسلحة منحرفة", "Political or moral description"),
    ("تفاصيل حياتك", "Ambiguous"),
    ("كتب فكرية منحرفة", "Ideological deviation"),
    ("جماعة ضالة منحرفة", "Religious deviation"),
    ("طائفة منحرفة", "Religious or sectarian deviation"),
    ("رموز منحرفة", "Ideological or moral deviation"),
]
for phrase, sense in sense_rules:
    mask = munharif & frame.sentence.astype(str).str.contains(phrase, regex=False)
    frame.loc[mask, "human_context_interpretation"] = sense
    frame.loc[mask, "semantic_sense_review"] = sense

frame["human_dataset_agreement"] = frame.human_offensiveness_review.eq(frame.gold_label)
frame.to_csv(DETAILED, index=False, encoding="utf-8-sig")

simple = frame[
    ["review_id", "word", "sentence", "gold_label", "model_prediction", "human_offensiveness_review"]
].copy()
simple.columns = [
    "Example ID", "Word", "Sentence", "Dataset label", "Model prediction", "Human review"
]
simple["Note"] = ""
simple.loc[simple["Dataset label"].ne(simple["Human review"]), "Note"] = "Human review disagrees with dataset label"
simple.to_csv(SIMPLE, index=False, encoding="utf-8-sig")

package = ROOT / "outputs" / "Hidden_Meaning_Final_Deliverables"
package.mkdir(parents=True, exist_ok=True)
shutil.copy2(SIMPLE, package / SIMPLE.name)
shutil.copy2(DETAILED, package / DETAILED.name)

print(f"Final reviewed examples: {len(simple)}")
print(f"Dataset-label disagreements: {int(simple['Note'].ne('').sum())}")
print(f"Simple columns: {len(simple.columns)}")
