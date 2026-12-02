# Experiment 08: Multi-Task MARBERTv2

## Question

Can one shared MARBERTv2 encoder learn the five MLMA tasks better than five separately fine-tuned models?

## Architecture

One MARBERTv2 encoder is shared by five task-specific heads:

- directness head;
- hostility head;
- target-attribute head;
- target-group head;
- annotator-sentiment head.

Every MLMA row has the five task annotations. During training, the row passes through the shared encoder and all applicable heads. The losses are combined, so the shared encoder receives information from all five tasks.

## Entry points

- `notebooks/SDP2_MLMA_Multitask_MARBERTv2.ipynb`
- `scripts/train_multitask.py`: server training implementation.
- `scripts/10_multitask.sh`: Slurm job.

## Seeds

The shared model was trained with seeds 42, 43, and 44.

## Included outputs

`results/` contains each seed's configuration, training history, five-task summary, row-level predictions, and the combined multi-seed summary.

## Main result

Compared with separate single-task MARBERTv2 training, the shared model improved hostility slightly but reduced the mean Macro F1 for directness, target attribute, target group, and annotator sentiment.

## Interpretation

Multi-task learning does not guarantee improvement. Sharing can help related tasks, but it can also create negative transfer when label structures, class imbalance, or optimization demands conflict.
