# Experiment 04: Contextual Embedding Analysis

## Question

Did full fine-tuning make contextual token representations more separable between OFF and NOT usage?

## Entry point

```text
notebooks/SDP2_03_Contextual_Embedding_Analysis_DRIVE_SAFE.ipynb
```

The notebook is designed for Google Drive or Colab storage because the complete vector store is too large for Git.

## Method

1. Tokenize the unified corpus without using PCA for classification.
2. Select tokens appearing in both OFF and NOT contexts.
3. Extract the same token occurrences from original MARBERTv2 and fine-tuned Experiment 5 MARBERTv2.
4. Measure silhouette and adjusted Rand index in the original 768-dimensional space.
5. Use PCA only for two-dimensional visualization.
6. Rank improved, degraded, strong, and weak tokens.

The full scan found 24,810 two-class tokens. The primary quantitative group contains 2,393 tokens with at least 20 OFF and 20 NOT contexts.

## Main results

| Metric | Original | Fine-tuned |
| --- | ---: | ---: |
| Mean silhouette | 0.0395 | 0.5626 |
| Mean ARI | 0.0440 | 0.6833 |

Fine-tuning improved 2,392 of the 2,393 primary tokens.

## Files

- `results/`: separation metrics, token comparisons, selections, and manifests.
- `figures/global_separation_means.png`: mean silhouette and ARI.
- `figures/top10_contextual_separation.png`: readable strong examples.
- `figures/weakest10_contextual_separation.png`: weak examples.
- `figures/global_pca_examples.png`: original and fine-tuned PCA examples.

## Limitations

High separation does not prove semantic understanding. Source, dialect, topic, or annotation shortcuts may also produce clusters. This result motivated sentence-level manual review rather than replacing it.
