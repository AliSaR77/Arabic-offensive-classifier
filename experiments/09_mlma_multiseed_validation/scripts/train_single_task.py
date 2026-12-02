import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from mlma_common import (
    ENCODERS,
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=ENCODERS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def collect(model, loader, device):
    model.eval()
    logits, truth = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**batch)
            logits.append(output.logits.float().cpu().numpy())
            truth.append(labels.numpy())
    return np.concatenate(truth), np.concatenate(logits)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; submit through Slurm with --gres=gpu:1.")
    set_seed(args.seed)
    frames = load_frames()
    checkpoint = ENCODERS[args.model]
    run_dir = OUTPUTS / "multiseed" / args.model / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / f"{args.task}_metrics.json"
    predictions_path = run_dir / f"{args.task}_predictions.csv"
    if metrics_path.exists() and predictions_path.exists():
        print("Already complete; skipping:", args.model, args.task, args.seed)
        return

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    encoder = fit_label_encoder(args.task, frames[args.task]["train"])
    labels = encoder.classes_.tolist()
    datasets = {
        split: TokenDataset(
            args.task,
            frame.head(64) if args.smoke_test else frame,
            encoder,
            tokenizer,
            args.max_length,
        )
        for split, frame in frames[args.task].items()
    }
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=2,
            pin_memory=True,
        )
        for split, dataset in datasets.items()
    }
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=len(labels),
        id2label={index: label for index, label in enumerate(labels)},
        label2id={label: index for index, label in enumerate(labels)},
        problem_type=(
            "multi_label_classification"
            if TASKS[args.task]["multilabel"]
            else "single_label_classification"
        ),
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = max(1, len(loaders["train"]) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )
    best_score, stale = -1.0, 0
    checkpoint_path = run_dir / f"{args.task}_best.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loaders["train"]:
            labels_tensor = batch.pop("labels").cuda(non_blocking=True)
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**batch, labels=labels_tensor)
                loss = output.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
        val_true, val_logits = collect(model, loaders["validation"], torch.device("cuda"))
        thresholds = (
            validation_thresholds(val_true, val_logits)
            if TASKS[args.task]["multilabel"]
            else None
        )
        _, val_macro, _ = predictions_and_scores(
            args.task, val_true, val_logits, thresholds
        )
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "val_macro_f1": val_macro}
        history.append(record)
        print(record, flush=True)
        if val_macro > best_score:
            best_score, stale = val_macro, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            stale += 1
            if stale >= 2:
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location="cuda", weights_only=True))
    val_true, val_logits = collect(model, loaders["validation"], torch.device("cuda"))
    thresholds = (
        validation_thresholds(val_true, val_logits)
        if TASKS[args.task]["multilabel"]
        else None
    )
    test_true, test_logits = collect(model, loaders["test"], torch.device("cuda"))
    predictions, macro, micro = predictions_and_scores(
        args.task, test_true, test_logits, thresholds
    )
    test_frame = frames[args.task]["test"].head(64) if args.smoke_test else frames[args.task]["test"]
    save_predictions(
        predictions_path, test_frame, args.task, encoder, test_true, predictions
    )
    metrics = {
        "model": args.model,
        "checkpoint": checkpoint,
        "task": args.task,
        "seed": args.seed,
        "macro_f1": macro,
        "micro_f1": micro,
        "test_rows": len(test_frame),
        "best_validation_macro_f1": best_score,
        "labels": labels,
        "thresholds": None if thresholds is None else dict(zip(labels, thresholds.tolist())),
        "history": history,
        "smoke_test": args.smoke_test,
    }
    atomic_json(metrics_path, metrics)
    if not args.smoke_test:
        checkpoint_path.unlink(missing_ok=True)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
