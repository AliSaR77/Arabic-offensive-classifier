from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE_DIR = REPOSITORY_ROOT / "docs" / "final_report" / "evidence"

parser = argparse.ArgumentParser(
    description="Reproduce the seven-source frozen-test error analysis."
)
parser.add_argument("--workbook", type=Path, required=True, help="Unified corpus XLSX file.")
parser.add_argument("--model", type=Path, required=True, help="Saved sequence-classification model directory.")
parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
args = parser.parse_args()

WORKBOOK = args.workbook.expanduser().resolve()
MODEL = args.model.expanduser().resolve()
args.output_dir.mkdir(parents=True, exist_ok=True)
OUT_CSV = args.output_dir / "per_source_internal_test_results.csv"
OUT_JSON = args.output_dir / "per_source_internal_test_metadata.json"
SEED = 42

train_df = pd.read_excel(WORKBOOK, sheet_name="Training_Master", dtype=str)
mlma_df = pd.read_excel(WORKBOOK, sheet_name="MLMA_External_Test", dtype=str)
train_df.columns = train_df.columns.str.strip()
mlma_df.columns = mlma_df.columns.str.strip()

training_unified = train_df.copy()
training_unified["source"] = training_unified["source"].astype(str).str.strip()
training_unified["offense_type"] = "Unavailable"
mlma_unified = mlma_df.copy()
mlma_unified["source"] = "MLMA"
cols = ["source", "source_id", "tweet_model", "original_label", "binary", "offense_type"]
unified = pd.concat([training_unified[cols], mlma_unified[cols]], ignore_index=True)
unified["tweet_model"] = unified["tweet_model"].fillna("").astype(str).str.strip()
unified["binary"] = unified["binary"].astype(str).str.strip().str.upper()
unified["offense_type"] = unified["offense_type"].fillna("Unavailable").astype(str).str.strip()
unified["stratify_key"] = unified["source"] + "__" + unified["binary"] + "__" + unified["offense_type"]

train, temp = train_test_split(unified, test_size=0.20, random_state=SEED, stratify=unified["stratify_key"])
validation, test = train_test_split(temp, test_size=0.50, random_state=SEED, stratify=temp["stratify_key"])
test = test.drop(columns=["stratify_key"]).reset_index(drop=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device).eval()

pred = []
probs = []
batch_size = 32
texts = test["tweet_model"].tolist()
with torch.inference_mode():
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start+batch_size], truncation=True, padding=True,
                          max_length=128, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.extend(p.cpu().numpy().tolist())
        pred.extend((p >= 0.5).long().cpu().numpy().tolist())

test["y_true"] = test["binary"].map({"NOT": 0, "OFF": 1}).astype(int)
test["y_pred"] = pred
test["off_probability"] = probs

rows = []
for source, group in test.groupby("source", sort=False):
    y = group["y_true"].to_numpy()
    yhat = group["y_pred"].to_numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        y, yhat, labels=[0, 1], zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    rows.append({
        "source": source,
        "rows": len(group),
        "off_rows": int((y == 1).sum()),
        "not_rows": int((y == 0).sum()),
        "accuracy": accuracy_score(y, yhat),
        "macro_f1": float(np.mean(f1)),
        "not_f1": float(f1[0]),
        "off_f1": float(f1[1]),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
        "errors": int((y != yhat).sum()),
    })

result = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
result.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
metadata = {
    "workbook": WORKBOOK.name,
    "model": MODEL.name,
    "seed": SEED,
    "split": "source+binary+offense_type stratified 80/10/10",
    "test_rows": len(test),
    "device": str(device),
}
OUT_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(result.to_string(index=False))
print(metadata)
