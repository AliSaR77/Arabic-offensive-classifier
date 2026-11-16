# Fine-tuning experiments

This directory contains the principal model-training workflows for Arabic offensive-language classification. The notebooks preserve data preparation, train/validation/test separation, fine-tuning, checkpoint selection, evaluation, and result interpretation.

## Files

- `notebooks/Experiments_Expanded_Corpus.ipynb` — fine-tuning experiments using the expanded Arabic corpus.
- `notebooks/SDP2_MLMA_Five_Experiments.ipynb` — the earlier five-task MLMA workflow with leakage-safe evaluation.

## Inputs and outputs

The notebooks use the clean corpus documented in `../data/`. The dataset workbook is included in the private repository for supervisor evaluation. The workflows produce metrics, task summaries, predictions, and figures when the required local model and data files are available. Model checkpoints are not committed.

## Reproduction

Create the documented environment, verify the dataset version, run the notebook cells in order, and record the random seed, split sizes, checkpoint, tokenizer, preprocessing configuration, and metric definitions.

## Interpretation

Scores must be interpreted with the task definition, data split, label mapping, and evaluation metric. Results from incompatible populations or label schemes must not be compared directly.
