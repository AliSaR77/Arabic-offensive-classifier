# Two-signal contextual offensiveness proof of concept

## Objective

The proof of concept tests whether a target-word contextual signal can improve the existing fine-tuned sentence classifier on manually labelled ambiguous-word examples.

The two signals are:

1. Sentence OFF probability from the fine-tuned Experiment 5 classifier.
2. Contextual offensiveness score for the target word:

   `cosine(vector, OFF centroid) - cosine(vector, NOT centroid)`

A positive contextual score indicates that the target-word vector is closer to its manually labelled OFF centroid. A negative score indicates that it is closer to the NOT centroid.

## Leakage control

- Centroids are calculated in the original 768-dimensional fine-tuned embedding space.
- PCA is used only for visualization.
- The evaluation uses three out-of-fold splits stratified within each word and human label.
- Validation examples never contribute to their centroids.
- A training example is excluded when its own contextual score is calculated.

## Eligible population

Five words had at least three manually labelled examples in both classes:

- كلب
- خنزير
- عبد
- منحرف
- وسخ

This produced 60 evaluable examples. خال، خيار، and خنازير were excluded from the quantitative fusion PoC because their minority class was too small or absent.

## Clusterability with manual labels

| Word | NOT | OFF | Cosine silhouette | Centroid cosine distance | Leave-one-out centroid accuracy |
|---|---:|---:|---:|---:|---:|
| كلب | 4 | 8 | 0.265 | 0.056 | 83.3% |
| خنزير | 3 | 9 | 0.352 | 0.037 | 75.0% |
| عبد | 8 | 4 | 0.521 | 0.153 | 91.7% |
| منحرف | 7 | 5 | 0.355 | 0.040 | 91.7% |
| وسخ | 7 | 5 | 0.318 | 0.046 | 83.3% |

The manually labelled contextual vectors therefore contain useful class-related structure, although separation is not perfect.

## Out-of-fold PoC results

| Method | Accuracy | OFF precision | OFF recall | OFF F1 | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|
| Sentence classifier | 80.0% | 74.4% | 93.5% | 82.9% | 10 | 2 |
| Context centroid | 86.7% | 89.7% | 83.9% | 86.7% | 3 | 5 |
| Logistic fusion layer | 76.7% | 74.3% | 83.9% | 78.8% | 9 | 5 |

## Interpretation

The contextual-word branch is promising. On this selected PoC sample, it improved accuracy by 6.7 percentage points and reduced false positives from 10 to 3. This directly addresses the existing model's tendency to treat words such as خنزير or وسخ as automatic evidence of offensiveness.

However, the contextual branch missed more offensive cases, increasing false negatives from 2 to 5. It should not simply replace the sentence classifier.

The first learned fusion layer did not improve performance. With only 60 eligible examples, the fusion weights are unstable and overfit the small selected sample. A second branch can help, but adding a layer does not guarantee an improvement.

## What this proves

The PoC provides evidence that the fine-tuned target-word embeddings contain contextual information related to the manual OFF/NOT distinction. It also shows that centroid similarity can reduce lexical false positives.

It does not yet prove general hidden-meaning understanding because:

- The sample is small and deliberately selected.
- Only five words are included in the quantitative PoC.
- Both signals originate from the same fine-tuned encoder.
- Three words lack enough examples in both classes.

## Recommended next model

1. Collect at least 20–30 human-labelled examples per class for every target word.
2. Keep the existing sentence classifier frozen initially.
3. Calculate leakage-safe contextual centroid scores.
4. Train and calibrate a small gated fusion model on a larger development set.
5. Let the model reduce the contextual branch weight when a centroid has low support or weak silhouette.
6. Compare sentence-only, centroid-only, and fusion models on a separate held-out human-labelled test set.

The present PoC supports continuing the contextual branch, but more labelled data are required before claiming that the combined model improves general performance.
