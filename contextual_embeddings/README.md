# Contextual embedding analysis

This directory investigates contextual representations produced by Arabic language models and examines whether offensive-language labels and related attributes are reflected in embedding geometry.

## Files

- `notebooks/SDP2_03_Contextual_Embedding_Analysis.ipynb` — complete embedding extraction, comparison, and analysis workflow.
- `scripts/` — supporting diagnostic scripts.
- `results/` — approved aggregate summaries and interpretation notes.

## Inputs and outputs

The notebook uses the project corpus and model configuration documented in the notebook and `../data/`. The included dataset workbook is provided for private supervisor evaluation only. Outputs include contextual representations, separation statistics, comparisons, and visual summaries. Large embeddings should remain local.

## Reproduction

Install the documented dependencies, confirm authorized local dataset and model paths, run the notebook in order, and record the model, tokenizer, preprocessing version, random seed, split manifest, and aggregation rule for each reported statistic.

## Interpretation limits

Embedding separation is evidence about representation geometry. It does not by itself demonstrate causal understanding, fairness, or robust generalization.
