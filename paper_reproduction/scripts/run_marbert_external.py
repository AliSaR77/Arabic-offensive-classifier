from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluation import evaluate_predictions, save_run

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(r"C:\Users\Alise\Desktop\arabic-offensive-classifier-updated\arabic-offensive-classifier\models\marbertv2_experiment1")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(frame: pd.DataFrame, tokenizer, model, batch_size=32):
    labels, probabilities = [], []
    texts = frame.tweet_model.astype(str).tolist()
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            probs = torch.softmax(model(**encoded).logits, dim=-1).cpu()
        probabilities.extend(probs[:, 1].tolist())
        labels.extend(["OFF" if value >= 0.5 else "NOT" for value in probs[:, 1]])
    result = frame.copy()
    result["predicted_label"] = labels
    result["off_probability"] = probabilities
    return result


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True).to(DEVICE).eval()
    assert model.config.id2label in ({0: "NOT", 1: "OFF"}, {"0": "NOT", "1": "OFF"})
    metrics = []
    for split in ["mlma_full", "shared_eval_900"]:
        frame = pd.read_csv(ROOT / "manifests" / f"{split}.csv")
        result = predict(frame, tokenizer, model)
        scored = evaluate_predictions(result, "MARBERTv2_Experiment1", split)
        scored.update({"model_path": str(MODEL_DIR), "device": str(DEVICE), "max_length": 128})
        save_run(result, scored, ROOT / "outputs", f"marbertv2_experiment1__{split}")
        metrics.append(scored)
        print(split, json.dumps(scored, ensure_ascii=False))
    pd.DataFrame(metrics).to_csv(ROOT / "outputs/marbert_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
