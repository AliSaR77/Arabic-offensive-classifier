# SDP2 Complete Project Notes

## The project in one sentence

This project investigates Arabic offensive language at two complementary levels:

1. **Track A - Context-aware binary detection:** decide whether an Arabic sentence is offensive, then improve that decision when a word has different meanings in different contexts.
2. **Track B - Fine-grained characterization:** go beyond OFF/NOT and study how the offense is expressed, what is targeted, and how different offensive-language tasks interact.

The tracks were implemented and evaluated separately, but they answer different parts of the same research problem.

```text
                 Arabic offensive-language analysis
                                |
             +------------------+------------------+
             |                                     |
 Track A: context-aware detection       Track B: fine-grained analysis
             |                                     |
 Is it offensive in this context?       How is the offense expressed?
```

---

# 1. Shared motivation

A basic offensive-language system gives one answer:

```text
Sentence -> OFF or NOT
```

That answer is useful, but it has two limitations.

First, the same Arabic word can be offensive in one sentence and harmless in another:

```text
أنت كلب
-> OFF: the word is used as an insult.

عنده كلب جديد
-> NOT: the word refers to an animal.
```

Second, even when a sentence is offensive, a binary label does not explain:

- whether the offense is direct or indirect;
- which type of hostility appears;
- which attribute is attacked;
- which group is targeted;
- or how the annotator perceives the statement.

Track A addresses the first limitation. Track B addresses the second.

---

# Track A - Context-aware binary detection

# 2. Corpus construction

We began by constructing one harmonized Arabic offensive-language corpus.

## 2.1 Data collection

We combined approximately seven Arabic datasets or sources. The resulting frozen corpus contained **71,585 texts**. Most examples came from social-media environments and included several Arabic dialects.

## 2.2 Preprocessing and quality control

Before model training, we:

- unified column names;
- mapped the source labels into a consistent binary scheme: `OFF` and `NOT`;
- cleaned and normalized the text;
- checked missing text and labels;
- removed duplicate cleaned texts;
- preserved source and source-row identifiers;
- combined the sources into one structured corpus;
- and created controlled training, validation, and testing partitions.

The purpose was not simply to collect more rows. It was to ensure that all experiments used traceable, consistent inputs.

---

# 3. Why MARBERTv2 was selected

We selected MARBERTv2 because the MARBERT family was pretrained primarily on Arabic social-media text and covers multiple Arabic dialects.

This matches our data better than an encoder trained mainly on formal Modern Standard Arabic.

A simplified MARBERTv2 classification pipeline is:

```text
Arabic sentence
      |
Tokenizer
      |
Embedding layer
      |
12 Transformer encoder layers
      |
Sentence representation
      |
Classification head
      |
OFF probability and NOT probability
```

The pretrained encoder already knows general Arabic patterns, but it was not originally trained specifically for our unified OFF/NOT task. Fine-tuning adapts its internal weights to our data.

---

# 4. The six model experiments

The experiments were not six unrelated models. Each one answered a controlled question about data composition, sampling, or encoder adaptation.

## Experiment 1 - Original corpus baseline

**Question:** How does the original training corpus perform on a completely external MLMA evaluation set?

- Training rows: 20,820.
- Evaluation: full external MLMA.
- Accuracy: 75.34%.
- Macro F1: 71.50%.
- NOT F1: 61.03%.
- OFF F1: 81.97%.
- Direct-offense false-negative rate: 17.79%.
- Indirect-offense false-negative rate: 27.63%.

**Finding:** This experiment gave the strongest external MLMA Macro F1 among Experiments 1-4. It also showed that indirect offense was harder than direct offense.

## Experiment 2 - Expanded corpus with AraTox

**Question:** Does adding much more training data, including AraTox, improve external generalization?

- Training rows: 68,239.
- Evaluation: full external MLMA.
- Accuracy: 74.27%.
- Macro F1: 69.83%.
- NOT F1: 58.26%.
- OFF F1: 81.40%.
- Direct FNR: 17.71%.
- Indirect FNR: 27.00%.

**Finding:** More training data did not automatically improve external Macro F1. Dataset compatibility mattered more than row count alone.

## Experiment 3 - Expanded corpus without AraTox

**Question:** Was AraTox responsible for the decrease in external performance?

- Training rows: 35,324.
- Evaluation: full external MLMA.
- Accuracy: 73.91%.
- Macro F1: 69.99%.
- NOT F1: 59.15%.
- OFF F1: 80.83%.
- Direct FNR: 18.91%.
- Indirect FNR: 29.30%.

**Finding:** Removing AraTox changed the result only slightly. AraTox alone did not explain the external-performance limitation.

## Experiment 4 - Source-balanced training

**Question:** Does preventing the largest source from dominating training improve external performance?

- Training rows: 68,239.
- Evaluation: full external MLMA.
- Accuracy: 73.61%.
- Macro F1: 69.08%.
- NOT F1: 57.24%.
- OFF F1: 80.92%.
- Direct FNR: 18.99%.
- Indirect FNR: 26.76%.

**Finding:** Source balancing reduced the direct-versus-indirect FNR gap, but it did not improve overall Macro F1.

## Experiment 5 - Unified seven-dataset model

**Question:** What performance can be achieved when all seven sources, including MLMA, are unified and split internally using a new controlled 80/10/10 partition?

- Total unified rows: 71,585.
- Complete internal test accuracy in the original experiment summary: 91.74%.
- Complete internal test Macro F1: 91.66%.
- NOT F1: 90.84%.
- OFF F1: 92.49%.

On the held-out MLMA portion inside this unified split:

- Accuracy: 76.95%.
- Macro F1: 68.76%.
- NOT F1: 52.76%.
- OFF F1: 84.75%.

**Finding:** The model achieved strong internal performance, but MLMA remained challenging even after MLMA examples were included in the unified data.

**Important interpretation:** Experiment 5 is a deployment-oriented internal experiment. Because MLMA participates in the unified split, this is not the same as evaluating on a completely external MLMA dataset.

## Experiment 6 - Frozen encoder versus full fine-tuning

**Question:** Is the classification head sufficient, or must the transformer encoder itself adapt?

We ran a controlled comparison on the same 7,159 held-out rows.

| Variant | Trainable parameters | Validation Macro F1 | Test accuracy | Test Macro F1 | NOT F1 | OFF F1 |
|---|---:|---:|---:|---:|---:|---:|
| Full fine-tuning | 162,842,882 | 91.48% | 91.40% | 91.30% | 90.38% | 92.22% |
| Frozen encoder | 1,538 | 77.68% | 78.24% | 78.11% | 76.43% | 79.79% |

The intended difference was simple:

```text
Frozen encoder:
12 transformer layers = locked
classification head = trainable

Full fine-tuning:
12 transformer layers = trainable
classification head = trainable
```

Full fine-tuning improved test Macro F1 by **13.189 percentage points**.

The 2,000-sample paired-bootstrap interval for this improvement was 12.147 to 14.193 percentage points.

- Full model correct and frozen model wrong: 1,213 rows.
- Frozen model correct and full model wrong: 271 rows.
- The encoder fingerprint changed only in full fine-tuning.
- The classification head changed in both experiments.

**Finding:** Updating the full encoder was important. The pretrained representation alone, followed by a newly trained classification head, was not sufficient to achieve the same performance.

This experiment proves encoder adaptation helped the classification task. It does not by itself prove that the encoder learned hidden meaning.

---

# 5. From fine-tuning to contextual embeddings

After confirming that fine-tuning changed the encoder and improved classification, we investigated what changed inside its representations.

## 5.1 What is a contextual embedding?

A contextual embedding is a numerical vector representing a word as it appears inside one specific sentence.

The vector for `كلب` in an insult does not have to be identical to the vector for `كلب` when it refers to an animal.

## 5.2 What we compared

For the same selected word occurrences, we extracted embeddings from:

1. the original pretrained MARBERTv2;
2. the fine-tuned Experiment 5 MARBERTv2.

Each vector contained 768 dimensions.

PCA was used to display these vectors in two dimensions. PCA was only a visualization tool; it was not the classifier and was not used for centroid cosine calculations.

## 5.3 Clustering findings

Fine-tuning improved OFF/NOT separation for several words.

Examples using silhouette score:

| Word | Original MARBERTv2 | Fine-tuned MARBERTv2 | Change |
|---|---:|---:|---:|
| كلب | -0.2536 | 0.6209 | +0.8745 |
| عبد | 0.1215 | 0.6836 | +0.5621 |
| خال | 0.4211 | 0.8491 | +0.4280 |
| خنزير | 0.0830 | 0.3774 | +0.2944 |
| منحرف | 0.0242 | 0.2687 | +0.2445 |
| وسخ | 0.0360 | 0.2739 | +0.2379 |

**Finding:** Fine-tuning did not merely improve the final classification head. It also reorganized internal contextual representations so OFF and NOT examples became more separable.

## 5.4 Why clustering was not enough

Better clustering does not automatically mean true semantic understanding. Separation can also come from:

- dataset source;
- dialect;
- topic;
- geographic terms;
- annotation patterns;
- or obvious lexical triggers.

Therefore, we moved from aggregate clustering to manual sentence-level verification.

---

# 6. Manual contextual review

We manually reviewed **95 sentences** across eight final words:

```text
كلب، خنزير، عبد، خال، خيار، منحرف، خنازير، وسخ
```

Every sentence received a human label:

- `OFF`: the word was used offensively;
- `NOT`: the word was used literally, neutrally, or non-offensively.

Only five words contained enough examples in both classes for quantitative fusion:

```text
كلب، خنزير، عبد، منحرف، وسخ
```

These five words provided **60 development examples**.

The other words remained useful qualitative cases, but they did not contain enough minority-class examples for reliable OFF/NOT centroids and validation.

The sentence classifier agreed with the human labels on approximately 78.9% of the 95 reviewed cases. Its OFF recall was high, but it sometimes predicted OFF simply because a strongly associated word appeared.

This exposed the lexical-trigger problem and motivated the contextual branch.

---

# 7. The two-branch hidden-meaning model

The proposed model combines sentence-level evidence with word-level contextual evidence.

```text
                         +-> Branch 1: sentence OFF probability ----+
Arabic sentence --------+                                           +-> Fusion -> Final OFF/NOT
                         +-> Branch 2: contextual word score --------+
```

## 7.1 Branch 1 - Fine-tuned sentence classifier

The complete sentence is processed by fine-tuned MARBERTv2:

```text
Sentence -> tokenizer -> fine-tuned MARBERTv2 -> classification head -> OFF probability
```

This branch sees the whole sentence, but it can still overreact to a suspicious word.

## 7.2 Branch 2 - Contextual-word evidence

If the sentence contains one of the supported target words:

1. locate the target word;
2. extract its final-layer 768-dimensional contextual embedding;
3. compare it with the OFF centroid for that word;
4. compare it with the NOT centroid;
5. calculate the contextual score.

```text
context score = cosine(vector, OFF centroid)
              - cosine(vector, NOT centroid)
```

- Positive score supports OFF.
- Negative score supports NOT.

A centroid is the average reference vector for a group of labelled examples.

## 7.3 Fusion layer

The fusion layer receives:

1. the sentence-model score;
2. the contextual-word score.

A standardized logistic-regression layer learns how to combine the signals and returns the final OFF probability.

MARBERTv2 was not retrained during fusion-layer training. Only the small combination layer was trained at this stage.

## 7.4 Leakage protection

The development procedure was designed to prevent a sample from giving away its answer:

- validation examples did not contribute to validation centroids;
- a training row was excluded from the centroid used to score itself;
- final test examples were not used to create centroids;
- final test examples were not used to train fusion;
- and test labels were not used to select the threshold.

---

# 8. Controlled two-branch evaluation

We created a new balanced challenge set containing 40 examples:

- five target words;
- eight sentences for each word;
- four OFF and four NOT examples per word;
- 20 OFF and 20 NOT examples overall.

## 8.1 Results

| Method | Accuracy | OFF precision | OFF recall | OFF F1 | Correct | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Sentence branch | 82.50% | 74.07% | 100% | 85.11% | 33 | 7 |
| Context branch | 87.50% | 89.47% | 85% | 87.18% | 35 | 5 |
| Combined model | **92.50%** | **86.96%** | **100%** | **93.02%** | **37** | **3** |

The combined confusion matrix was:

```text
True NOT: 17
False positives: 3
False negatives: 0
True OFF: 20
```

## 8.2 Main finding

Compared with the sentence branch, the combined model:

- increased accuracy by 10 percentage points;
- increased OFF F1 from 85.11% to 93.02%;
- improved OFF precision from 74.07% to 86.96%;
- preserved 100% OFF recall;
- and reduced errors from seven to three.

This is proof-of-concept evidence that contextual-word embeddings provided useful information beyond the sentence classifier.

## 8.3 Remaining errors

All three remaining errors were false positives.

1. `عيب تقول لأخوك الصغير يا كلب حتى لو كنت معصب`
   - The sentence contains an offensive expression but condemns its use.
   - The model detected the expression but not the speaker's intention.

2. `قميصي وسخ من شغل الحديقة ولازم أغيره`
   - `وسخ` literally describes a dirty shirt.
   - The contextual branch moved the result toward NOT, but the final probability remained 0.5077.

3. `ابني رجع من المدرسة وحذاؤه وسخ بالطين`
   - `وسخ` literally describes a dirty shoe.
   - The contextual branch moved the result toward NOT, but the final probability remained 0.5276.

## 8.4 Limitation

The 40 examples were manually constructed and deliberately balanced across five words. They form a controlled challenge set, not a random sample of natural social-media frequency.

Therefore, the correct conclusion is:

> The two-branch approach is promising for the tested context-dependent words, but a larger naturally collected evaluation set is required before claiming general improvement across Arabic social-media language.

---

# 9. Why Track B was needed

Track A improved the reliability of the binary decision:

```text
Is this sentence OFF or NOT in this context?
```

But even the improved model still returns only one binary label. It does not explain the structure of the offense.

This creates the transition to Track B:

> Track A improves whether the system predicts offense. Track B investigates how the offense is expressed and characterized.

---

# Track B - Controlled MLMA reconstruction and modern extension

# 10. What MLMA adds

The MLMA study defines five related tasks:

1. **Directness:** direct or indirect expression.
2. **Hostility:** the form of hostility present.
3. **Target attribute:** which attribute is attacked.
4. **Target group:** which group is targeted.
5. **Annotator sentiment:** the annotator's emotional interpretation.

Instead of returning only `OFF`, MLMA studies the internal dimensions of offensive language.

---

# 11. What we reconstructed

We tested three broad families.

## 11.1 Historical and classical reconstruction

- Majority baseline.
- TF-IDF Logistic Regression.
- Separate-task BiLSTM, called STSL: one BiLSTM model per task.
- Multi-task BiLSTM, called MTSL: one shared BiLSTM with task-specific outputs.

## 11.2 Modern single-task extension

We fine-tuned four modern Arabic encoders separately for each of the five tasks:

- MARBERTv2;
- MARBERT;
- AraBERT-Twitter;
- CAMeLBERT-DA.

## 11.3 Modern multi-task extension

We trained one shared MARBERTv2 encoder with five task-specific output heads.

For a training sample, the shared encoder learns from the sentence while the relevant task head calculates the prediction for its task.

## 11.4 Multiple seeds

Transformer experiments were repeated with seeds 42, 43, and 44.

The data rows remained fixed. The seed changed initialization and training order. Repeating the experiment tested whether conclusions were stable rather than lucky.

Macro F1 was the primary metric because it gives equal importance to common and rare labels.

---

# 12. Historical reconstruction versus the published paper

## 12.1 Single-task historical results

| Task | Published paper STSL | Our reconstructed STSL | Best modern single-task mean |
|---|---:|---:|---:|
| Directness | 0.840 | 0.585 | 0.671 |
| Hostility | 0.310 | 0.399 | 0.439 |
| Target attribute | 0.630 | 0.399 | 0.556 |
| Target group | 0.040 | 0.260 | 0.446 |
| Annotator sentiment | 0.120 | 0.265 | 0.291 |

### Fair conclusion

The fair comparison is **our reconstructed STSL versus our modern encoders**, because both use our identical frozen test rows.

On those identical rows, the best modern encoder mean was higher than reconstructed STSL on all five tasks.

This is the correct sense in which the modern encoders beat the historical reconstruction.

### Contextual paper comparison

The paper values are historical context only:

- the paper STSL is higher for directness and target attribute;
- our modern mean is higher for hostility, target group, and annotator sentiment.

These are not strict wins or losses because the paper's exact test rows were not released.

## 12.2 Multi-task historical results

| Task | Published paper MTSL | Reconstructed BiLSTM MTSL | Modern multi-task MARBERTv2 mean |
|---|---:|---:|---:|
| Directness | 0.760 | 0.6423 | 0.6316 |
| Hostility | 0.330 | 0.3806 | 0.3945 |
| Target attribute | 0.410 | 0.3913 | 0.5071 |
| Target group | 0.150 | 0.3304 | 0.2889 |
| Annotator sentiment | 0.170 | 0.2559 | 0.2837 |

On our identical frozen rows:

- modern multi-task MARBERTv2 was higher for hostility, target attribute, and annotator sentiment;
- reconstructed MTSL was higher for directness and target group.

Compared contextually with the paper, the published MTSL result was higher only for directness. Again, this is descriptive rather than a strict ranking because the evaluation populations differ.

---

# 13. Why our historical reconstruction did not match the paper exactly

Our reconstruction is controlled and reproducible, but it is not an exact numerical reproduction.

The main reasons are:

1. **The exact paper split was unavailable.**
   - The paper reported split percentages but did not release the row-level training, validation, and test assignments.
   - We therefore created our own frozen, leakage-safe split.

2. **Several historical resources were unavailable or difficult to reproduce exactly.**
   - The historical implementation depended on an old DyNet and CUDA environment.
   - Exact Babylon cross-lingual embeddings and some resource-handling details were not fully recoverable.

3. **Some implementation details were under-specified.**
   - Small differences in preprocessing, vocabulary handling, initialization, optimization, and model selection can change the final score.

4. **The released data showed discrepancies with paper-reported distributions.**
   - In particular, the released directness labels did not perfectly match the distribution described in the publication.

5. **Randomness affects neural models.**
   - That is why our modern transformer experiments used three seeds rather than relying on one run.

The correct statement is:

> We performed a controlled reconstruction and modern extension of MLMA, not an exact numerical replication of every published score.

---

# 14. Four-encoder single-task findings

The best encoder differed by task.

| Task | Best encoder | Three-seed Macro-F1 mean | Standard deviation | Runner-up |
|---|---|---:|---:|---|
| Directness | MARBERTv2 | 0.6712 | 0.0072 | MARBERT |
| Hostility | CAMeLBERT-DA | 0.4392 | 0.0081 | AraBERT-Twitter |
| Target attribute | AraBERT-Twitter | 0.5563 | 0.0228 | CAMeLBERT-DA |
| Target group | AraBERT-Twitter | 0.4462 | 0.0560 | CAMeLBERT-DA |
| Annotator sentiment | AraBERT-Twitter | 0.2913 | 0.0041 | MARBERT |

**Finding:** No encoder won every task.

This means encoder choice should depend on the task rather than assuming one Arabic transformer is universally best.

Target group had the largest variation among these winning results, indicating greater seed sensitivity and task difficulty.

---

# 15. Single-task versus multi-task MARBERTv2

This comparison isolates whether sharing one MARBERTv2 encoder helped the five tasks.

| Task | Single-task mean | Multi-task mean | Multi minus single |
|---|---:|---:|---:|
| Directness | 0.6712 | 0.6316 | -0.0397 |
| Hostility | 0.4221 | 0.3945 | -0.0275 |
| Target attribute | 0.5163 | 0.5071 | -0.0092 |
| Target group | 0.3475 | 0.2889 | -0.0586 |
| Annotator sentiment | 0.2772 | 0.2837 | +0.0065 |

**Finding:** Multi-task MARBERTv2 improved only annotator sentiment on the three-seed mean.

It reduced performance for directness, hostility, target attribute, and target group.

This is evidence of mostly **negative transfer** under the tested configuration. Negative transfer means that sharing the encoder caused tasks to interfere rather than help one another.

Multi-task learning is therefore not automatically better. Its success depends on task compatibility, loss balancing, label distributions, and sampling strategy.

---

# 16. Track B key findings

1. **Modern encoders beat our historical STSL reconstruction on all five tasks when evaluated fairly on identical frozen rows.**
2. **No single encoder was best for every task.**
3. **MARBERTv2 was strongest for directness.**
4. **CAMeLBERT-DA was strongest for hostility.**
5. **AraBERT-Twitter was strongest for target attribute, target group, and annotator sentiment.**
6. **Multi-task MARBERTv2 showed mostly negative transfer.**
7. **Only annotator sentiment improved under the three-seed multi-task mean.**
8. **Multiple seeds were necessary because some tasks, especially target group, were less stable.**
9. **Paper comparisons are contextual, not strict, because the original row-level split and some historical resources were unavailable.**
10. **The reconstruction is still valuable because it creates a documented, repeatable baseline and a fair foundation for modern extensions.**

---

# 17. How the two tracks relate without pretending they are one model

The two tracks use different datasets and answer different questions.

| Track A | Track B |
|---|---|
| Binary OFF/NOT detection | Five fine-grained MLMA tasks |
| Custom harmonized seven-source corpus | MLMA corpus and labels |
| Context-dependent word interpretation | Offense characteristics |
| Sentence and contextual-word branches | Single-task and multi-task learning |
| Controlled 40-example challenge set | Frozen MLMA task evaluation |

They should remain separate experimental sections, connected by one research objective:

> Build Arabic offensive-language systems that are both more context-aware and more informative than a simple keyword-driven OFF/NOT classifier.

The clean transition is:

> Track A improved the reliability of the binary decision for context-dependent words. However, it still produced only OFF or NOT. Track B therefore investigated the richer dimensions of offensive language through the five MLMA tasks.

---

# 18. Proposed future integration

The natural future system would connect the components without claiming that this integration has already been completed.

```text
Arabic sentence
      |
Shared modern Arabic encoder
      +-> Binary OFF/NOT head
      +-> Directness head
      +-> Hostility head
      +-> Target-attribute head
      +-> Target-group head
      +-> Annotator-sentiment head

Selected contextual word
      |
Contextual centroid branch
      |
Correction evidence for the binary prediction
```

This future model would provide:

1. a context-aware binary decision;
2. a fine-grained characterization of the offense;
3. traceable word-level evidence;
4. and structured outputs suitable for a user-facing tool.

This architecture is **future work**. The completed project provides its experimental components and evidence, but it has not yet trained them as one unified model.

---

# 19. Final project conclusion

The complete project can be summarized as follows:

```text
Seven-source Arabic corpus
        |
Six controlled MARBERTv2 experiments
        |
Evidence that full encoder adaptation matters
        |
Original-versus-fine-tuned contextual analysis
        |
Manual verification of ambiguous words
        |
Two-branch context-aware proof of concept
        |
MLMA historical reconstruction
        |
Modern single-task and multi-task extension
        |
One future goal: context-aware and fine-grained Arabic offense analysis
```

The strongest Track A conclusion is:

> Full encoder fine-tuning substantially outperformed a frozen encoder, fine-tuning improved contextual separation, and combining sentence-level and contextual-word evidence improved controlled challenge-set accuracy from 82.5% to 92.5%.

The strongest Track B conclusion is:

> Modern Arabic encoders outperformed our reconstructed historical STSL models on identical frozen rows, but the best encoder differed by task and multi-task sharing caused mostly negative transfer.

Together, the tracks show that Arabic offensive-language analysis benefits from both **context-sensitive representations** and **task-specific fine-grained evaluation**.

---

# 20. Short presentation version

If time is limited, explain the project using this sequence:

1. We combined seven Arabic sources into a cleaned corpus of 71,585 texts.
2. We ran six controlled experiments to study data composition, source balance, unified training, and encoder freezing.
3. Full fine-tuning achieved 91.30% Macro F1 in the controlled ablation, compared with 78.11% when the encoder was frozen.
4. We then compared original and fine-tuned contextual embeddings and found stronger OFF/NOT separation after fine-tuning.
5. We manually reviewed 95 contextual examples and built a two-branch sentence-plus-context model.
6. On a controlled 40-example challenge set, fusion improved accuracy from 82.5% to 92.5%.
7. This completed Track A: context-aware binary detection.
8. Binary prediction still did not describe the type or target of offense, which motivated Track B.
9. We reconstructed the five MLMA tasks using historical, classical, modern single-task, and modern multi-task approaches.
10. Modern encoders beat our reconstructed STSL models fairly on all five tasks, but no encoder won every task.
11. Multi-task MARBERTv2 improved only annotator sentiment and showed mostly negative transfer elsewhere.
12. The two tracks remain separate experiments but support one goal: more context-aware and informative Arabic offensive-language analysis.

