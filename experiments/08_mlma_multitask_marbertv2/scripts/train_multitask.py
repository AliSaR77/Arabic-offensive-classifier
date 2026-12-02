import argparse
import json
import random
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from mlma_common import (
    OUTPUTS,
    TASKS,
    TokenDataset,
    atomic_json,
    fit_label_encoder,
    load_frames,
    predictions_and_scores,
    save_predictions,
    set_seed,
    validation_thresholds,
)


CHECKPOINT = "UBC-NLP/MARBERTv2"


class MultiTaskMARBERT(nn.Module):
    def __init__(self, label_counts):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(CHECKPOINT)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict(
            {task: nn.Linear(hidden, count) for task, count in label_counts.items()}
        )

    def forward(self, task, **inputs):
        output = self.encoder(**inputs)
        pooled = output.last_hidden_state[:, 0]
        return self.heads[task](self.dropout(pooled))


def collect(model, task, loader):
    model.eval()
    logits, truth = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                values = model(task, **batch)
            logits.append(values.float().cpu().numpy())
            truth.append(labels.numpy())
    return np.concatenate(truth), np.concatenate(logits)


def task_loss(task, logits, labels):
    if TASKS[task]["multilabel"]:
        return nn.BCEWithLogitsLoss()(logits, labels.float())
    return nn.CrossEntropyLoss()(logits, labels.long())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; use a Slurm GPU job.")
    set_seed(args.seed)
    frames = load_frames()
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, use_fast=True)
    encoders = {
        task: fit_label_encoder(task, frames[task]["train"]) for task in TASKS
    }
    labels = {task: encoder.classes_.tolist() for task, encoder in encoders.items()}
    datasets, loaders = {}, {}
    for task in TASKS:
        datasets[task], loaders[task] = {}, {}
        for split, frame in frames[task].items():
            used = frame.head(64) if args.smoke_test else frame
            datasets[task][split] = TokenDataset(
                task, used, encoders[task], tokenizer, 128
            )
            loaders[task][split] = DataLoader(
                datasets[task][split],
                batch_size=args.batch_size,
                shuffle=(split == "train"),
                num_workers=2,
                pin_memory=True,
            )
    output = OUTPUTS / "multitask_marbertv2" / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "multitask_five_task_summary.csv"
    if summary_path.exists() and not args.smoke_test:
        print("Completed result exists; skipping:", summary_path)
        return
    model = MultiTaskMARBERT({task: len(values) for task, values in labels.items()}).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = sum(len(loaders[task]["train"]) for task in TASKS) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )
    best, stale = -1.0, 0
    checkpoint_path = output / "best.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(TASKS)
        random.Random(args.seed + epoch).shuffle(order)
        losses = []
        for task in order:
            for batch in loaders[task]["train"]:
                truth = batch.pop("labels").cuda(non_blocking=True)
                batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(task, **batch)
                    loss = task_loss(task, logits, truth)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach().cpu()))
        validation_scores = {}
        for task in TASKS:
            y_true, logits = collect(model, task, loaders[task]["validation"])
            thresholds = (
                validation_thresholds(y_true, logits)
                if TASKS[task]["multilabel"]
                else None
            )
            validation_scores[task] = predictions_and_scores(
                task, y_true, logits, thresholds
            )[1]
        mean_score = float(np.mean(list(validation_scores.values())))
        record = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "mean_validation_macro_f1": mean_score,
            **{f"{task}_validation_macro_f1": value for task, value in validation_scores.items()},
        }
        history.append(record)
        print(record, flush=True)
        if mean_score > best:
            best, stale = mean_score, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            stale += 1
            if stale >= 2:
                break
    model.load_state_dict(torch.load(checkpoint_path, map_location="cuda", weights_only=True))
    rows = []
    for task in TASKS:
        val_true, val_logits = collect(model, task, loaders[task]["validation"])
        thresholds = (
            validation_thresholds(val_true, val_logits)
            if TASKS[task]["multilabel"]
            else None
        )
        test_true, test_logits = collect(model, task, loaders[task]["test"])
        predictions, macro, micro = predictions_and_scores(
            task, test_true, test_logits, thresholds
        )
        test_frame = frames[task]["test"].head(64) if args.smoke_test else frames[task]["test"]
        save_predictions(
            output / f"{task}_predictions.csv",
            test_frame,
            task,
            encoders[task],
            test_true,
            predictions,
        )
        rows.append(
            {
                "model": "MultiTask_MARBERTv2",
                "task": task,
                "seed": args.seed,
                "macro_f1": macro,
                "micro_f1": micro,
                "test_rows": len(test_frame),
                "labels": json.dumps(labels[task], ensure_ascii=False),
                "thresholds": None
                if thresholds is None
                else json.dumps(dict(zip(labels[task], thresholds.tolist()))),
            }
        )
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    atomic_json(
        output / "config.json",
        {
            "checkpoint": CHECKPOINT,
            "seed": args.seed,
            "pooling": "first token [CLS]",
            "heads": {task: len(values) for task, values in labels.items()},
            "single_label_loss": "cross_entropy",
            "multilabel_loss": "binary_cross_entropy_with_logits",
            "best_mean_validation_macro_f1": best,
            "smoke_test": args.smoke_test,
        },
    )
    if not args.smoke_test:
        checkpoint_path.unlink(missing_ok=True)
    archive_path = output.parent / f"multitask_seed_{args.seed}.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output.rglob("*"):
            if path.is_file() and path.name != "best.pt":
                archive.write(path, path.relative_to(OUTPUTS))
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print("Results archive:", archive_path, flush=True)


if __name__ == "__main__":
    main()
