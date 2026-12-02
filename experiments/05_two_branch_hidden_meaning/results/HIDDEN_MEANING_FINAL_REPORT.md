# Final context-dependent word review

## Final scope

The final main analysis uses eight Arabic words with meanings that change by context:

كلب، خنزير، عبد، خال، خيار، منحرف، خنازير، وسخ

The words طفل and محترم were removed because the reviewed samples did not provide enough useful semantic contrast. Geographic, political, and identity words were also removed from the main hidden-meaning review.

## Evidence

- Frozen corpus: 71,585 Arabic texts.
- Contextual embedding population: 653,615 token-context occurrences.
- Complete evidence set for the eight words: 1,001 occurrences.
- Human-review sample: 95 sentences.
- Every review row now has a first human offensiveness decision.
- The detailed file preserves the original dataset label, model prediction, probabilities, PCA coordinates, and semantic notes.
- The presentation file contains only seven easy-to-follow columns.

## Human-review distribution

| Word | NOT | OFF | Total |
|---|---:|---:|---:|
| كلب | 4 | 8 | 12 |
| خنزير | 3 | 9 | 12 |
| عبد | 8 | 4 | 12 |
| خال | 10 | 2 | 12 |
| خيار | 10 | 1 | 11 |
| منحرف | 7 | 5 | 12 |
| خنازير | 0 | 12 | 12 |
| وسخ | 7 | 5 | 12 |

Class imbalance is retained because it reflects the reviewed contexts. Words with only one or two offensive examples, such as خيار and خال, should be presented as qualitative case studies rather than independent statistical evaluations.

## Main comparison

- The human reviewer disagreed with the dataset label in 31 of 95 sentences.
- Dataset-label agreement with the first human review: 67.4%.
- Model agreement with the first human review: 78.9%.
- Accuracy against the manual labels: 78.9% (75 of 95 sentences).
- OFF precision: 71.0%.
- OFF recall: 95.7%.
- OFF F1-score: 81.5%.
- Correct NOT predictions: 31.
- False positives: 18.
- False negatives: 2.
- Correct OFF predictions: 44.

These values are descriptive results from a deliberately selected case-study sample. They are not whole-corpus accuracy estimates.

The model has high offensive recall but lower precision. It detects almost every manually labeled offensive sentence, but it also incorrectly marks several non-offensive contexts as offensive.

## Agreement by word

| Word | Agreement with human review |
|---|---:|
| خنازير | 100.0% |
| خنزير | 91.7% |
| عبد | 83.3% |
| كلب | 83.3% |
| وسخ | 75.0% |
| منحرف | 66.7% |
| خال | 66.7% |
| خيار | 63.6% |

## Analysis of the 20 model disagreements

- 9 cases: the model did not resolve the contextual meaning or polysemy.
- 6 cases: a potentially offensive word acted as a lexical trigger in a context judged non-offensive.
- 3 cases: the source sentence was truncated or lacked sufficient context.
- 2 cases: the offense depended on a broader target, figurative meaning, or sentence-level context.

These categories are diagnostic descriptions of the observed errors. They are not automatically verified linguistic ground truth.

## Two-signal proof of concept

A leakage-safe proof of concept was completed for the five words with at least three human-labelled examples in each class: كلب، خنزير، عبد، منحرف، and وسخ.

- Sentence classifier accuracy: 80.0%.
- Context-centroid accuracy: 86.7%.
- Initial fusion-layer accuracy: 76.7%.
- The centroid branch reduced false positives from 10 to 3, but increased false negatives from 2 to 5.

The result shows that contextual target-word embeddings contain useful information and can reduce lexical false alarms. The initial learned fusion layer did not improve performance, indicating that more labelled data and better calibration are needed before a combined model can be claimed as superior.

## Important semantic findings

- خنازير was judged to be a figurative insult toward people in all 12 reviewed examples, including examples labeled NOT by the dataset.
- منحرف had several distinct senses: sexual, religious, ideological, organizational, political/moral, and ambiguous.
- عبد appeared as part of personal names in neutral contexts and as a degrading label in offensive contexts.
- كلب and خنزير alternated between literal animal references and insults.
- خيار appeared as choice/option, a positive description, a vegetable, and one sexual context.
- وسخ described situations or concepts in some sentences and directly insulted people in others.

## Interpretation

Fine-tuning produces strong separation in the embedding space, but the human review shows why aggregate clustering is not enough. A model may detect an offensive-looking token while missing whether that token is literal, figurative, part of a name, or embedded in a different word. Sentence-level human review therefore adds evidence that the earlier token-only analysis could not provide.

## Limitation

The completed manual labels are the decisions of one reviewer. No second-reviewer adjudication was conducted. The results should therefore be described as a single-reviewer manual case study, not universal ground truth.
