# Experiment 07: Four Arabic Encoder Comparison

## Question

Which pretrained Arabic encoder works best for each of the five MLMA tasks when every model uses identical frozen test rows?

## Encoders

- MARBERTv2
- MARBERT
- AraBERT-Twitter
- CAMeLBERT-DA

Each encoder is fine-tuned separately for each task. This is single-task training: one model and task-specific head per task.

## Entry points

- `notebooks/SDP2_MLMA_Four_Encoder_Comparison.ipynb`
- `notebooks/04_MARBERTv2_Five_Tasks_and_Final_Analysis.ipynb`

## Included results

- `results/arabic_transformers/`: row-level predictions and metrics for the four encoders.
- `results/four_encoder_comparison/`: verified scores, bootstrap intervals, paired tests, and figure.
- `results/marbertv2_five_tasks/`: MARBERTv2-specific metrics and error inventory.

## Three-seed means

| Task | Best encoder | Mean Macro F1 |
| --- | --- | ---: |
| Directness | MARBERTv2 | 0.6712 |
| Hostility | CAMeLBERT-DA | 0.4392 |
| Target attribute | AraBERT-Twitter | 0.5563 |
| Target group | AraBERT-Twitter | 0.4462 |
| Annotator sentiment | AraBERT-Twitter | 0.2913 |

## Finding

No encoder wins every task. Encoder selection is task dependent, and the strongest modern encoder should be compared with historical models only on the identical frozen rows.

## Limitation

The absolute paper comparison remains contextual because the original paper test rows were not released.
