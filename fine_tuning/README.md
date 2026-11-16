# Fine-tuning experiments

## Purpose

This component contains the expanded-corpus fine-tuning notebook covering training, validation, testing, checkpoint selection, and final evaluation. The five-experiment notebook is also retained for the earlier MLMA task experiments.

## Contents

- `notebooks/` — the complete five-experiment fine-tuning notebook.
- `scripts/` — reusable preparation and verification scripts.
- `configs/` — seeds and experiment settings.
- `results/` — summarized metrics and approved figures.

## How to run

Open the notebook in `notebooks/`, install the documented dependencies, verify the authorized dataset path, and run the cells in order. Do not commit restricted input text or model checkpoints.

## Reproducibility

Record the model checkpoint, tokenizer, data split, random seed, preprocessing version, and evaluation metrics for each run.
