# Experiment 05: Two-Branch Hidden-Meaning Proof of Concept

## Goal

Test whether contextual evidence for selected ambiguous words can complement the fine-tuned sentence classifier.

## Architecture

### Branch 1: sentence classifier

The fine-tuned Experiment 5 MARBERTv2 model returns an OFF probability for the complete sentence.

### Branch 2: contextual word score

If the sentence contains an eligible reviewed word:

1. extract that word's contextual embedding;
2. calculate cosine similarity to its OFF centroid;
3. calculate cosine similarity to its NOT centroid;
4. compute `context score = OFF similarity - NOT similarity`.

If no eligible word exists, the system uses the sentence branch as the fallback.

### Fusion

The sentence logit and context score are standardized and passed to a two-feature logistic-regression layer. The transformer, sentence head, embeddings, and centroids remain frozen while the fusion layer is fitted.

## Reviewed words

Five words had enough manually reviewed OFF and NOT contexts for quantitative development:

- كلب
- خنزير
- عبد
- منحرف
- وسخ

Other reviewed words remained qualitative because one class was too small.

## Entry points

- `notebooks/SDP2_Two_Branch_Hidden_Meaning_Model.ipynb`: complete Colab workflow.
- `scripts/`: manual-review processing, cluster analysis, inference, fusion, and reporting utilities.

## Evaluation design

- Naturally occurring reviewed contexts support centroids and fusion development.
- Forty newly written examples are protected from fusion training and used once for final testing.
- The two feature-producing branches remain frozen during fusion training.

## Final results

| Method | Accuracy | OFF F1 | Correct | Errors |
| --- | ---: | ---: | ---: | ---: |
| Sentence branch | 82.5% | 0.8511 | 33 | 7 |
| Context branch | 87.5% | 0.8718 | 35 | 5 |
| Combined model | 92.5% | 0.9302 | 37 | 3 |

## Files

- `results/FINAL_SIMPLE_HUMAN_REVIEW.csv`: simplified manual review table.
- `results/new_untouched_test_examples.csv`: protected 40-example test.
- `results/reviewed_context_vectors.npz`: compact reviewed vectors.
- `results/two_signal_poc_results.csv`: final branch comparison.
- `results/two_signal_poc_oof_predictions.csv`: out-of-fold development predictions.
- `figures/`: PCA, agreement, accuracy, and fusion figures.

## Limitation

This is a proof of concept for five known words, not evidence of a general hidden-meaning solution across the complete 71,585-text domain. The final examples are untouched by fusion training but manually constructed.
