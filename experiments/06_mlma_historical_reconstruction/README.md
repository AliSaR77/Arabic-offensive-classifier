# Experiment 06: Historical MLMA Reconstruction

## Goal

Reconstruct the accessible Arabic part of the 2019 MLMA study using frozen, leakage-safe rows and compare historical baselines under one controlled implementation.

This is a controlled reconstruction, not an exact numerical reproduction. The original paper did not release its exact row split, Babylon embeddings, or every historical configuration.

## Tasks

1. Directness
2. Hostility
3. Target attribute
4. Target group
5. Annotator sentiment

Directness, target attribute, and target group are single-label tasks. Hostility and annotator sentiment are multi-label tasks.

## Entry points

Run in order:

1. `notebooks/01_Arabic_MLMA_Data_and_Frozen_Splits.ipynb`
2. `notebooks/02_Arabic_MLMA_Classical_Baselines.ipynb`
3. `notebooks/03_Arabic_MLMA_STSL_and_MTSL_BiLSTM.ipynb`

## Included evidence

- `frozen_splits_seed42/`: task-level train, validation, and test rows.
- `results/arabic_classical/`: majority and TF-IDF Logistic Regression predictions and summaries.
- `results/arabic_bilstm/`: STSL and MTSL BiLSTM predictions and summaries.
- `results/historical_models_vs_paper.png`: published values beside reconstructed results.

## Evaluation rules

- Frozen test rows are reused across all reconstructed and modern models.
- Macro F1 is the main metric.
- Multi-label thresholds are chosen on validation data only.
- Published paper values are descriptive context, not a fair direct ranking.

## Main finding

The reconstructed historical results differ from the published paper because the split and several resources are unavailable. The reconstruction is still useful because it creates a fair same-row baseline for the modern encoders in Experiment 7.
