import json
import os
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
WORKSPACE = ROOT / "workspace"
SPLITS = WORKSPACE / "frozen_splits_seed42"
RESULTS = WORKSPACE / "results"
OUTPUTS = ROOT / "outputs"

TASKS = {
    "directness": {"column": "directness", "multilabel": False},
    "hostility": {"column": "sentiment", "multilabel": True},
    "target_attribute": {"column": "target", "multilabel": False},
    "target_group": {"column": "group", "multilabel": False},
    "annotator_sentiment": {"column": "annotator_sentiment", "multilabel": True},
}

ENCODERS = {
    "MARBERTv2": "UBC-NLP/MARBERTv2",
    "MARBERT": "UBC-NLP/MARBERT",
    "AraBERT_Twitter": "aubmindlab/bert-base-arabertv02-twitter",
    "CAMeLBERT_DA": "CAMeL-Lab/bert-base-arabic-camelbert-da",
}


def prepare_workspace():
    manifest = SPLITS / "split_manifest.json"
    if manifest.exists():
        return
    archive = DATA_DIR / "mlma_final_results.zip"
    if not archive.exists():
        raise FileNotFoundError(
            f"Missing {archive}. Upload the Drive file mlma_final_results.zip into data/."
        )
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as source:
        source.extractall(WORKSPACE)
    if not manifest.exists():
        raise RuntimeError("The archive extracted, but frozen_splits_seed42/split_manifest.json is missing.")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_frames():
    prepare_workspace()
    frames = {}
    for task in TASKS:
        frames[task] = {
            split: pd.read_csv(SPLITS / task / f"{split}.csv", dtype={"HITId": str})
            for split in ("train", "validation", "test")
        }
    return frames


def fit_label_encoder(task, training):
    config = TASKS[task]
    column = config["column"]
    if config["multilabel"]:
        return MultiLabelBinarizer().fit(
            [str(value).split("_") for value in training[column]]
        )
    return LabelEncoder().fit(training[column])


def encode_labels(task, frame, encoder):
    column = TASKS[task]["column"]
    if TASKS[task]["multilabel"]:
        return encoder.transform(
            [str(value).split("_") for value in frame[column]]
        ).astype("float32")
    return encoder.transform(frame[column]).astype("int64")


class TokenDataset(Dataset):
    def __init__(self, task, frame, encoder, tokenizer, max_length=128):
        self.labels = encode_labels(task, frame, encoder)
        self.tokens = tokenizer(
            frame["tweet"].astype(str).tolist(),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.tokens.items()}
        item["labels"] = torch.tensor(self.labels[index])
        return item


def sigmoid(values):
    return 1 / (1 + np.exp(-values))


def validation_thresholds(y_true, logits):
    probabilities = sigmoid(logits)
    thresholds = np.full(y_true.shape[1], 0.5)
    for column in range(y_true.shape[1]):
        candidates = []
        for threshold in np.arange(0.10, 0.91, 0.05):
            score = f1_score(
                y_true[:, column],
                probabilities[:, column] >= threshold,
                zero_division=0,
            )
            candidates.append((score, -abs(threshold - 0.5), threshold))
        thresholds[column] = max(candidates)[2]
    return thresholds


def predictions_and_scores(task, y_true, logits, thresholds=None):
    if TASKS[task]["multilabel"]:
        predictions = (sigmoid(logits) >= thresholds).astype(int)
        fixed_labels = None
    else:
        predictions = logits.argmax(axis=1)
        fixed_labels = np.unique(y_true)
    macro = f1_score(
        y_true, predictions, labels=fixed_labels, average="macro", zero_division=0
    )
    micro = f1_score(
        y_true, predictions, labels=fixed_labels, average="micro", zero_division=0
    )
    return predictions, float(macro), float(micro)


def save_predictions(path, frame, task, encoder, y_true, predictions):
    output = frame[["row_uid", "HITId", "tweet"]].reset_index(drop=True).copy()
    if TASKS[task]["multilabel"]:
        true_values = encoder.inverse_transform(y_true.astype(int))
        predicted_values = encoder.inverse_transform(predictions.astype(int))
    else:
        true_values = [[value] for value in encoder.inverse_transform(y_true.astype(int))]
        predicted_values = [[value] for value in encoder.inverse_transform(predictions.astype(int))]
    output["true"] = [json.dumps(list(value), ensure_ascii=False) for value in true_values]
    output["predicted"] = [
        json.dumps(list(value), ensure_ascii=False) for value in predicted_values
    ]
    output.to_csv(path, index=False, encoding="utf-8-sig")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)
