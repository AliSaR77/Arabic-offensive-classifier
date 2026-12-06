# Experiment 03: Full Fine-Tuning Versus Frozen Encoder

## Question

Did Experiment 5 update the transformer encoder, and does updating the encoder perform better than training only the classification head?

## Controlled design

Both variants use the same:

- MARBERTv2 checkpoint and tokenizer;
- train, validation, and test rows;
- random seed;
- maximum sequence length;
- optimizer and epoch limit;
- model-selection rule.

The only controlled change is whether the MARBERTv2 encoder parameters are trainable.

## Entry points

- `notebooks/Experiment5_Full_vs_Frozen_MARBERTv2.ipynb`: clean notebook.
- `notebooks/Experiment5_Full_vs_Frozen_MARBERTv2_EXECUTED.ipynb`: executed evidence copy.

## Results

| Variant | Accuracy | Macro F1 | Interpretation |
| --- | ---: | ---: | --- |
| Full fine-tuning | 91.40% | 91.30% | Encoder and classification head updated |
| Frozen encoder | 78.24% | 78.11% | Classification head updated only |

Macro F1 improved by 0.1319, or 13.19 percentage points, when the encoder was trainable.

## Evidence files

- `results/full_vs_frozen_exact_comparison.csv`
- `results/full_vs_frozen_paired_statistics.csv`
- `results/experiment5_model_metadata.json`
- `results/full_vs_frozen_performance.png`

The notebook also records encoder and head fingerprints to confirm which parameters changed.

## Conclusion

The final system uses full fine-tuning. Freezing reduced computation but caused a large performance loss on the same test rows.
