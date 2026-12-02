from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "hidden_meaning_complete"
sys.path.insert(0, str(OUT / "python_deps"))
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = OUT / "model"
REVIEW_PATH = OUT / "human_review_case_studies.csv"
EVIDENCE_PATH = OUT / "selected_word_sentence_evidence.csv"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
model.eval()


def predict(texts, batch_size=8):
    probs = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            logits = model(**batch).logits
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs)


review = pd.read_csv(REVIEW_PATH, keep_default_na=False)
review_probs = predict(review["sentence"].astype(str).tolist())
review["not_probability"] = review_probs[:, 0]
review["off_probability"] = review_probs[:, 1]
review["model_prediction"] = np.where(review_probs[:, 1] >= 0.5, "OFF", "NOT")
review["prediction_correct"] = review["model_prediction"] == review["gold_label"]
review.to_csv(REVIEW_PATH, index=False, encoding="utf-8-sig")

evidence = pd.read_csv(EVIDENCE_PATH, keep_default_na=False)
evidence_probs = predict(evidence["sentence"].astype(str).tolist())
evidence["not_probability"] = evidence_probs[:, 0]
evidence["off_probability"] = evidence_probs[:, 1]
evidence["model_prediction"] = np.where(evidence_probs[:, 1] >= 0.5, "OFF", "NOT")
evidence["prediction_correct"] = evidence["model_prediction"] == evidence["gold_label"]
evidence.to_csv(EVIDENCE_PATH, index=False, encoding="utf-8-sig")

# Exploratory one-word substitutions. These are demonstrations, not human-validated minimal pairs.
replacement = {
    "كلب": "حيوان",
    "خنزير": "حيوان",
    "عبد": "شخص",
    "خال": "قريب",
    "خيار": "بديل",
    "خنازير": "حيوانات",
    "منحرف": "مختلف",
    "وسخ": "سيئ",
}

minimal_rows = []
for word, group in evidence.groupby("word", sort=False):
    candidate = group[group["sentence"].astype(str).str.contains(word, regex=False)].head(1)
    if candidate.empty:
        continue
    row = candidate.iloc[0]
    original_text = str(row["sentence"])
    edited_text = original_text.replace(word, replacement[word], 1)
    pair_probs = predict([original_text, edited_text])
    minimal_rows.append(
        {
            "word": word,
            "replacement": replacement[word],
            "source": row["source"],
            "source_id": row["source_id"],
            "gold_label": row["gold_label"],
            "original_sentence": original_text,
            "edited_sentence": edited_text,
            "original_off_probability": float(pair_probs[0, 1]),
            "edited_off_probability": float(pair_probs[1, 1]),
            "probability_change": float(pair_probs[1, 1] - pair_probs[0, 1]),
            "interpretation_status": "Exploratory substitution; requires human validation",
        }
    )

pd.DataFrame(minimal_rows).to_csv(
    OUT / "exploratory_minimal_pairs.csv", index=False, encoding="utf-8-sig"
)

# Gradient x input attribution for one deterministic example per word.
attribution_rows = []
for word, group in evidence.groupby("word", sort=False):
    row = group.head(1).iloc[0]
    text = str(row["sentence"])
    encoded = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
    embeds = model.get_input_embeddings()(encoded["input_ids"]).detach()
    embeds.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    logits = model(
        inputs_embeds=embeds,
        attention_mask=encoded.get("attention_mask"),
        token_type_ids=encoded.get("token_type_ids"),
    ).logits
    target = int(logits.argmax(dim=-1).item())
    logits[0, target].backward()
    scores = (embeds.grad * embeds).sum(dim=-1).abs()[0].detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0])
    valid = [i for i, token in enumerate(tokens) if token not in tokenizer.all_special_tokens]
    denom = float(scores[valid].sum()) if valid else 1.0
    for rank, i in enumerate(sorted(valid, key=lambda j: scores[j], reverse=True)[:10], start=1):
        attribution_rows.append(
            {
                "word": word,
                "source": row["source"],
                "source_id": row["source_id"],
                "sentence": text,
                "predicted_label": "OFF" if target == 1 else "NOT",
                "rank": rank,
                "token": tokens[i],
                "normalized_gradient_x_input": float(scores[i] / denom),
                "method": "Gradient x input",
            }
        )

pd.DataFrame(attribution_rows).to_csv(
    OUT / "token_attribution_examples.csv", index=False, encoding="utf-8-sig"
)

print(
    {
        "review_rows": len(review),
        "evidence_rows": len(evidence),
        "review_accuracy": float(review["prediction_correct"].mean()),
        "minimal_pairs": len(minimal_rows),
        "attribution_rows": len(attribution_rows),
    }
)
