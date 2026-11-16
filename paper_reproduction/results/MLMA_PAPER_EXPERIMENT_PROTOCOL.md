# MLMA Paper Experimental Protocol Reconstruction

## Purpose

This document reconstructs the experiments reported in Ousidhoum et al. (2019), *A Multilingual and Multi-Aspect Hate Speech Analysis Dataset*. It separates:

1. details explicitly stated in the paper;
2. evidence available in the released repository;
3. missing information that prevents exact numerical replication; and
4. the protocol we will use for a transparent reproduction and later modern comparison.

## 1. What the paper actually evaluates

The paper does **not** use `NOT` versus `OFF` as its main experimental task. It treats every annotation aspect as a separate prediction task:

| Task | Type | Labels described by the paper |
|---|---|---|
| Directness | Binary, single-label | direct, indirect |
| Hostility type (called `Tweet` in Table 4) | Multilabel | abusive, hateful, offensive, disrespectful, fearful, normal |
| Target attribute | Multiclass, single-label | origin, gender, sexual orientation, religion, disability/special needs, other |
| Target group | Multiclass, single-label | 16 groups, including individual, women, African, immigrants, refugees, religious groups, and other |
| Annotator sentiment | Multilabel | disgust, shock, anger, sadness, fear, confusion, indifference |

Directness excludes tweets whose hostility annotation is exactly the single label `normal`. Hostility and annotator sentiment are multilabel tasks. Target attribute and target group are single-label tasks.

## 2. Data used

The complete released corpus contains:

| Language | Rows |
|---|---:|
| English | 5,647 |
| French | 4,014 |
| Arabic | 3,353 |
| Total | 13,014 |

The paper says the final data were produced after majority voting over five annotators per tweet. Earlier in the collection description it also mentions three annotators; this refers to an earlier annotation stage and should not be confused with the final-dataset statement.

## 3. Compared systems

| Abbreviation | Reconstructed meaning | Languages | Tasks trained jointly |
|---|---|---|---|
| Majority | Predict the most frequent label | One | One |
| LR | Bag-of-words logistic regression | One | One |
| STSL | Single-task, single-language BiLSTM | One | One |
| MTSL | Multitask, single-language Sluice/BiLSTM | One | Multiple |
| STML | Single-task, multilingual BiLSTM | English + French + Arabic | One |
| MTML | Multitask, multilingual Sluice/BiLSTM | English + French + Arabic | Multiple |

The paper's model-description paragraph initially lists STSL, STML, and MTML, but the result tables and analysis also include MTSL. The meaning above follows the table abbreviations and surrounding analysis.

## 4. Explicitly reported settings

### Classical baseline

- Features in the code: scikit-learn `CountVectorizer()` followed by `TfidfTransformer()`, both with library defaults.
- Single-label classifier: `LogisticRegression(n_jobs=1, C=1e5)`.
- Multilabel classifier: `ClassifierChain(LogisticRegression())`.
- Majority baseline: scikit-learn `DummyClassifier()`; its exact behavior depends on the installed scikit-learn version because no strategy is specified.
- Preprocessing: the baseline calls the released `clean_text()` function. It lowercases, removes a long list of symbols, normalizes several Latin accented characters, replaces selected punctuation with spaces, and removes NLTK English stopwords. The same English-stopword operation is applied regardless of language.
- The development file is loaded by the baseline functions but is not used for fitting, selection, or threshold tuning.

### Neural models

- Encoder: one-layer bidirectional LSTM.
- Hidden-layer dimension: 200.
- Multitask architecture: Sluice network.
- Sluice representation: shared and private subspaces.
- Constraint: orthogonality penalty between the two subspaces.
- Multilingual embeddings evaluated: Babylon and MUSE.
- Embeddings used for the reported multilingual experiments: Babylon, because they performed better on these data.
- Initial learning rate: 0.1.
- Learning-rate decay: used, but schedule not reported.
- Optimizer: simple stochastic gradient descent.
- Gaussian-noise standard deviation: 2.
- Cross-stitch initialization: `imbalanced`.
- Framework: DyNet, using its automatic minibatch function.

The repository's example command adds the following executable settings:

- DyNet seed: `123`.
- Three GPUs and automatic batching.
- One recurrent layer and hidden size `200`.
- Cross-stitch enabled with two subspaces.
- Orthogonality constraint weight `0.1` on matrices `1` and `2`.
- Early-stopping patience `3`.
- All three languages and all five tasks.
- Babylon embeddings.
- Imbalanced cross-stitch initialization.
- Classification threshold `0.1`.

The command does not specify the number of epochs, optimizer, activation, or noise. It therefore inherits the script defaults: `30` epochs, SGD, `tanh`, and noise sigma `0.2`. This creates an unresolved conflict with the paper, which reports Gaussian-noise standard deviation `2`.

### Split and evaluation

- Split ratio: 80% training, 10% development, 10% test.
- All compared methods use the same split.
- Reported scores are calculated on the test set.
- The development set tunes the decision threshold for every binary subproblem in multilabel tasks.
- Primary reported metrics: macro-F1 and micro-F1.

## 5. Arabic scores that the reproduction must target

The complete score table is stored in `mlma_paper_arabic_reported_scores.csv`.

Important reference points:

- Directness STSL: macro-F1 `0.84`, micro-F1 `0.72`.
- Hostility MTML and STML: macro-F1 `0.35`.
- Target attribute STSL: macro-F1 `0.63`.
- Target group LR: macro-F1 `0.40`; STML has the highest reported micro-F1, `0.64`.
- Annotator sentiment MTML: macro-F1 `0.21`.

These values are targets for comparison, not guaranteed reproducible values, because the exact split and several settings were not released.

## 6. Released-code audit

The complete official repository **does contain the experimental implementation**. The earlier dataset ZIP contains only CSV files and must not be mistaken for the repository archive. Relevant files are:

- `annotated_data_processing.py`: baseline text cleaning;
- `baseline_classifiers.py`: majority, TF-IDF logistic regression, and classifier-chain baselines;
- `constants.py`: task, language, label, embedding, and optimizer constants;
- `predictors.py`: neural predictors and layers;
- `run_sluice_net.py`: command-line interface and model execution;
- `sluice_net.py`: Sluice network training and evaluation;
- `utils.py`: data loading, embeddings, metrics, and logging.

Important implementation observations:

1. The neural data loader tokenizes only with whitespace splitting; it does not call the baseline `clean_text()` function.
2. The neural loader does not automatically exclude exact single-`normal` rows from directness. The input split files must already implement that population choice.
3. The repository contains no script that reconstructs the original 80/10/10 split, and no original split manifests are supplied.
4. Multilabel evaluation uses one global threshold passed on the command line. The README demonstrates `0.1`; no automated development-set threshold search is implemented.
5. Training shuffles examples with Python's `random.shuffle`, while the example sets only `--dynet-seed 123`. The Python and NumPy seeds are not explicitly fixed in the runner.
6. Early stopping monitors a size-weighted average of development scores across languages/tasks and reloads the best saved model.
7. The released macro-F1 implementation appears to contain a denominator bug: after replacing micro precision/recall with macro precision/recall, it does not recompute `divisor = precision + recall`. Code-faithful and corrected metrics must therefore both be reported.

## 7. Information still missing or ambiguous

The following details are required for exact numerical replication but are unavailable:

- train/development/test row identities;
- random seed and whether the split was stratified;
- duplicate handling;
- exact Babylon embedding files, dimensionality, vocabulary handling, and whether embeddings were frozen;
- the exact executed command for each reported table row;
- whether the README example matches the final paper runs;
- learning-rate decay behavior/version in the installed DyNet release;
- dropout, gradient clipping, parameter initialization, and other neural regularization;
- threshold search range, resolution, criterion, and final threshold per experiment;
- treatment of labels absent from a language or split;
- number of runs, model-selection rule, uncertainty intervals, and statistical tests;
- exact scikit-learn, scikit-multilearn, NLTK, NumPy, pandas, and DyNet versions.

The implementation substantially improves reproducibility, but the absent split manifests, version-sensitive defaults, paper/README noise conflict, and metric issue still prevent guaranteed numerical replication.

## 8. Reproduction classification

Our work will be called a **faithful reconstruction**, not an exact replication.

- **Exact numerical replication:** not guaranteed without the original split manifests, exact executed commands, dependencies, and embeddings.
- **Code-faithful reproduction:** run a preserved compatible environment with the released implementation and document its original behavior, including known quirks.
- **Corrected reproduction:** preserve the architecture/protocol but repair verified metric, seeding, preprocessing, and leakage problems.
- **Faithful reconstruction:** reimplement the stated models/settings in a maintained framework while explicitly recording deviations.
- **Modern extension:** our MARBERTv2 and newer baselines, evaluated separately on a controlled common split.

This wording must be preserved in the progress report and final dissertation.

## 9. Frozen reconstruction protocol

### Phase A - Preserve the historical task

1. Use the official released English, French, and Arabic CSV files unchanged.
2. Record file hashes and dataset counts.
3. Parse underscore-separated multilabel fields into multi-hot targets.
4. Exclude exact single-`normal` rows only from the directness task.
5. Create one permanent 80/10/10 split manifest shared by every reconstructed model.
6. Group normalized duplicate texts before splitting to prevent leakage.
7. Use seed `42` for the primary manifest and publish its row IDs.
8. Because the original split is unavailable, repeat training with five prespecified seeds (`42`, `43`, `44`, `45`, `46`) and report mean, standard deviation, and the fixed-seed result.

The grouped split is a documented leakage-control improvement over the underspecified historical protocol. It may change the published scores and must be labeled as such.

### Phase B - Recreate baselines in increasing complexity

Run in this order:

1. Majority baseline.
2. Word bag-of-words logistic regression.
3. STSL one-layer BiLSTM.
4. MTSL Sluice/BiLSTM.
5. STML multilingual BiLSTM.
6. MTML multilingual Sluice/BiLSTM.

Each implementation must write its full configuration, predictions, per-label metrics, macro-F1, micro-F1, runtime, and random seed.

### Phase C - Resolve unspecified choices before training

For every unreported setting, create a frozen configuration file. Tune only on the development set. Never select settings from test performance. Historical settings should be preserved where reported: one layer, hidden size 200, SGD, initial learning rate 0.1, Gaussian noise SD 2, and Babylon embeddings if the exact resources can be recovered.

If Babylon cannot be recovered, record the replacement as a deviation and run MUSE as the closest paper-mentioned alternative. Do not silently substitute MARBERT or another contextual model inside the historical reproduction.

### Phase D - Modern comparison

After the historical reconstruction is frozen, compare modern models on exactly the same manifests:

- TF-IDF logistic regression and linear SVM;
- multilingual BERT or XLM-R;
- original MARBERTv2;
- our fine-tuned MARBERTv2 Experiment 5;
- any later proposed novelty model.

This phase is an extension of the paper, not part of its reproduction.

## 10. Reporting rules

- Never compare our binary `NOT/OFF` score directly with the paper's directness score; they are different tasks.
- Compare a model with Table 3 or Table 4 only when its task labels and evaluation population match.
- Always state whether a score uses the official 3,353-row Arabic release or the cleaned 3,346-row project dataset.
- Report macro-F1 and micro-F1 for paper-aligned tasks.
- For new binary offensive detection, additionally report class-wise F1, confusion matrix, direct and indirect false-negative rates, and uncertainty across seeds.
- Keep published values, reconstructed values, and modern-extension values in separate columns.
- For released-code experiments, report both the original code-faithful metric and the corrected scikit-learn macro/micro-F1 computed from saved predictions.
- Report the paper's noise sigma `2` and the README/example inherited sigma `0.2` as separate configurations until provenance is resolved.

## 11. Immediate next executable task

Create and validate the permanent multilingual split manifests for the five paper tasks, including duplicate grouping, multilabel stratification where feasible, hashes, seed records, and leakage checks. No model should be trained before those manifests are frozen.

