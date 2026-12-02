# Final MLMA reconstruction package

## What this package contains

This folder is the checked, presentation-ready result of the Arabic MLMA reconstruction and modern extension. It does not retrain any model. It verifies all saved predictions and explains what can and cannot be claimed.

## Final validation status

- 60 single-task transformer runs verified (4 encoders × 5 tasks × 3 seeds).
- 15 multi-task evaluations verified (5 tasks × 3 seeds).
- All 75 prediction files were rescored from row-level outputs.
- The frozen test-row order matched across every model and seed.
- No scientific training job failed. The only logged error was the first GPU test, which used the wrong working directory and was corrected before training.

## Main findings

1. There is no universal best encoder. MARBERTv2 is best for directness; CAMeLBERT-DA is best for hostility; AraBERT-Twitter is best for target attribute, target group and annotator sentiment.
2. Multi-task MARBERTv2 does not give a general improvement. Across three seeds, it improves only annotator sentiment (+0.007 Macro F1) and lowers the other four tasks.
3. One seed was misleading. Seed 42 suggested multi-task directness improved slightly, but the three-seed mean is lower by 0.040.
4. A simple TF-IDF logistic-regression model remains very competitive for target group (0.4466), essentially matching the best transformer mean (0.4462).
5. The published paper values are reference points, not exact replication targets, because the original row split, embeddings and several executed settings were not released.

## Files to use

- `SDP2_MLMA_Final_Analysis.ipynb`: short presentation notebook with the verified results.
- `MLMA_Reconstruction_Final_Report_Section.docx`: editable report-ready explanation.
- `tables/`: exact values used in the notebook and report.
- `figures/`: PNG versions for Word/Google Docs and SVG versions for high-quality editing.
- `validation_audit.json`: the validation record.
- `verified_findings.json`: machine-readable conclusions.

## How to explain the experiment

The single-task experiment trains a separate model for each label task. The multi-task experiment trains one shared MARBERTv2 encoder with five task-specific output heads. Seeds 42, 43 and 44 repeat training with different random starting conditions while keeping the data split unchanged. Averaging the three seeds checks whether a result is stable rather than lucky.

## Reporting language

Call the historical work a **faithful reconstruction**, not an exact replication. Call the transformer experiments a **modern controlled extension**. Do not directly rank the published and reconstructed values as if they were produced on the same test rows.
