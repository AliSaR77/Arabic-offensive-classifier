# Experiment 02: Five Controlled Fine-Tuning Corpus Studies

## Question

How do corpus expansion, AraTox inclusion, source balancing, and final unification affect MARBERTv2 performance and external transfer?

## Entry point

Open:

```text
notebooks/Experiments_Expanded_Corpus.ipynb
```

Change only the data paths. The notebook contains the preprocessing, split, fine-tuning, evaluation, and result-export pipeline.

## Experimental designs

| Experiment | Training design | Evaluation purpose |
| --- | --- | --- |
| 1 | Original 20,820-row corpus | Baseline and fully unseen MLMA transfer |
| 2 | Expanded 68,239-row corpus with AraTox | Effect of more data and dialect diversity |
| 3 | Expanded 35,324-row corpus without AraTox | AraTox ablation |
| 4 | Source-balanced 68,239-row corpus | Effect of reducing source dominance |
| 5A | Unified 71,585-row corpus | Final internal deployment evaluation |
| 5B | Held-out MLMA subset inside Experiment 5 | Source-specific challenge view |

## Verified results

| Run | Evaluation | Accuracy | Macro F1 | NOT F1 | OFF F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Experiment 1 | Full external MLMA | 75.34% | 71.50% | 61.03% | 81.97% |
| Experiment 2 | Full external MLMA | 74.27% | 69.83% | 58.26% | 81.40% |
| Experiment 3 | Full external MLMA | 73.91% | 69.99% | 59.15% | 80.83% |
| Experiment 4 | Full external MLMA | 73.61% | 69.08% | 57.24% | 80.92% |
| Experiment 5A | Unified internal test | 91.74% | 91.66% | 90.84% | 92.49% |
| Experiment 5B | Held-out MLMA subset | 76.95% | 68.76% | 52.76% | 84.75% |

The same values are saved in `results/corpus_experiment_results.csv`. The separately saved deployment checkpoint scored Macro F1 0.9205 and accuracy 0.9214 on the same 7,159 internal test rows (`docs/final_report/evidence/per_source_internal_test_results.csv`); it is a different run from Experiment 5A and the two are not averaged.

## Main finding

Experiment 5A is the strongest in-domain model, while Experiment 1 is the cleanest evidence of transfer to a completely unseen MLMA source. Increasing corpus size did not automatically improve external Macro F1.

## Important boundary

Experiment 5B is not fully external because other MLMA rows were used during unified training. It must not replace Experiment 1 as the external-generalization result.

## Large output

The final Experiment 5 checkpoint is not committed because `model.safetensors` exceeds the normal GitHub file limit. Its configuration and measured behavior are preserved in Experiments 3–5 and the repository [`MODEL_CARD.md`](../../project_information/MODEL_CARD.md).
