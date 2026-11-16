from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

from evaluation import evaluate_predictions, save_run

ROOT = Path(__file__).resolve().parent
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-ar-en"
CLASSIFIER_MODEL = "cardiffnlp/twitter-roberta-base-offensive"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def english_tweet_preprocess(text: str) -> str:
    tokens = []
    for token in str(text).split():
        if token.startswith("@") and len(token) > 1:
            token = "@user"
        elif token.lower() in {"user", "@user"}:
            token = "@user"
        elif token.startswith("http") or token.lower() in {"url", "<url>"}:
            token = "http"
        tokens.append(token)
    return " ".join(tokens)


def batched(values, size):
    for start in range(0, len(values), size):
        yield start, values[start:start + size]


def translate(texts, tokenizer, model, batch_size=32):
    translated = []
    for start, batch in batched(list(texts), batch_size):
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=128, num_beams=1)
        translated.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        print(f"Translated {min(start + len(batch), len(texts))}/{len(texts)}", flush=True)
    return translated


def classify(texts, tokenizer, model, batch_size=32):
    predictions, off_probabilities = [], []
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    off_id = next((i for i, label in id2label.items() if "off" in label and "not" not in label), 1)
    for start, batch in batched(list(texts), batch_size):
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
        with torch.inference_mode():
            probs = torch.softmax(model(**encoded).logits, dim=-1).cpu()
        off = probs[:, off_id].numpy()
        off_probabilities.extend(off.tolist())
        predictions.extend(["OFF" if value >= 0.5 else "NOT" for value in off])
    return predictions, off_probabilities, id2label


def main():
    started = time.time()
    frame = pd.read_csv(ROOT / "manifests/shared_eval_900.csv")
    print("Loading translation model", TRANSLATION_MODEL, flush=True)
    trans_tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL)
    trans_model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL).to(DEVICE).eval()
    frame["translated_text"] = translate(frame.tweet_model.astype(str).tolist(), trans_tokenizer, trans_model)
    del trans_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    frame["classifier_text"] = frame.translated_text.map(english_tweet_preprocess)
    print("Loading English classifier", CLASSIFIER_MODEL, flush=True)
    cls_tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL)
    cls_model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_MODEL).to(DEVICE).eval()
    predictions, probabilities, mapping = classify(frame.classifier_text.tolist(), cls_tokenizer, cls_model)
    frame["predicted_label"] = predictions
    frame["off_probability"] = probabilities
    metrics = evaluate_predictions(frame, "translation_opusmt_roberta", "shared_eval_900")
    metrics.update({
        "translation_model": TRANSLATION_MODEL,
        "english_classifier": CLASSIFIER_MODEL,
        "classifier_id2label": mapping,
        "device": str(DEVICE),
        "translation_decoding": "deterministic greedy decoding (num_beams=1)",
        "translation_batch_size": 32,
        "classification_batch_size": 32,
        "elapsed_seconds": time.time() - started,
    })
    save_run(frame, metrics, ROOT / "outputs", "translation_opusmt_roberta__shared_eval_900")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
