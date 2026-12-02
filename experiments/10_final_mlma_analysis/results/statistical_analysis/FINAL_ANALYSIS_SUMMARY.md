# Final Error, Statistical, and Novelty Findings

- Evaluation uses the same frozen test records for every model within each task.
- 2,000 paired bootstrap samples estimate 95% Macro-F1 intervals.
- 2,000 swaps per comparison test paired differences.

## Best observed model by task

- annotator_sentiment: STSL (Macro F1 0.2654)
- directness: MARBERTv2 (Macro F1 0.6633)
- hostility: MARBERTv2 (Macro F1 0.4318)
- target_attribute: MARBERTv2 (Macro F1 0.5329)
- target_group: best_classical (Macro F1 0.4466)

## Statistical boundary

- 2 of 15 prespecified paired comparisons remain significant after Holm correction.
- Confidence intervals and paired tests quantify test-sample uncertainty; they do not measure variation across training seeds or remove uncertainty from annotation quality and the reconstructed protocol.

## Novelty evidence

- 382 LR–MARBERT disagreement cases were exported.
- Contextual-advantage and lexical-advantage labels are candidate sets, not causal conclusions.
- The blinded review file must be annotated before claims about implicit context, lexical shortcuts, dialect, or ambiguity are made.