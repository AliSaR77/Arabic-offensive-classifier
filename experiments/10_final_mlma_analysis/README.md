# Experiment 10: Final MLMA Analysis

## Purpose

Create the final verified comparison across historical reconstruction, four modern encoders, single-task learning, multi-task learning, repeated seeds, and the published paper context.

## Entry point

```text
notebooks/SDP2_MLMA_Final_Analysis_Colab.ipynb
```

The notebook reads the frozen results rather than retraining models. It regenerates summary tables and figures from saved row-level evidence.

## Included verification

- `results/validation_audit.json`: final artifact audit.
- `results/verified_findings.json`: machine-readable key findings.
- `results/statistical_analysis/`: bootstrap intervals, paired randomization tests, per-label metrics, text-length analysis, and error tables.
- `figures/`: final publication and presentation figures.
- `results/FINAL_MLMA_README.md`: detailed original final-package notes.

## Correct comparison rules

1. Modern and reconstructed models may be ranked directly only when they use the same frozen rows.
2. Published paper values are historical context because the original rows were unavailable.
3. A best-per-task modern table must not imply that one encoder won every task.
4. Single-task and multi-task MARBERTv2 comparisons must use the three-seed means.

## Key findings

- Best modern single-task encoder means exceed reconstructed STSL on all five identical-row comparisons.
- Modern multi-task MARBERTv2 exceeds reconstructed MTSL on hostility, target attribute, and annotator sentiment.
- Reconstructed MTSL remains higher on directness and target group.
- Shared MARBERTv2 improves only hostility relative to separate MARBERTv2 means.
- Published results cannot be claimed as exactly reproduced or beaten.

## Final output

The main project report is available under `../../docs/final_report/`.
