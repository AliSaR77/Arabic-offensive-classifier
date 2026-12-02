# SDP 2 Project Log

This is the running project record for the four-person SDP team. Entries are append-only. Any correction must be added as a new entry that identifies the earlier entry being corrected.

## Step 001 - Complete review of the final SDP 1 report

- **Date:** 2026-10-02
- **What we did:** Read all 58 pages of `COSC06-SDP1.pdf`, including the abstract, research questions, related work, dataset descriptions, preprocessing, experiments, results, feasibility assessment, SDP 2 plan, Gantt chart, conclusion, references, tables, and figures. Text extraction was checked against rendered pages containing the main tables and figures.
- **Why we did it:** Establish an evidence-based starting point for SDP 2 and separate work reported as completed from work that was only proposed.
- **Files/data used:** `<local-downloads>\COSC06-SDP1.pdf` (5,801,767 bytes; 58 pages). No dataset files were opened or modified.
- **Code or files created:** `PROJECT_LOG.md`, `DECISION_LOG.md`, and `SDP2_INITIAL_ASSESSMENT.md`. Temporary page renders were created under `tmp/pdfs/sdp1_render/` only to inspect the PDF visually.
- **Decisions made:** Treat SDP 1 results as **reported results, not yet independently reproduced**. Keep all datasets untouched until the team approves the SDP 2 protocol. Use the user's current three-class target (Direct Offensive, Indirect Offensive, Not Offensive) as the planning target, while leaving the actual mapping rules pending the dataset audit.
- **Reported SDP 1 data/results:**
  - L-HSAB was reported as 5,846 raw rows and 5,754 rows after removing 92 duplicates. The post-deduplication binary distribution was reported as 2,178 Offensive and 3,576 Not Offensive.
  - MLMA Arabic was reported as 3,353 rows: 2,438 Offensive and 915 Not Offensive. Within the Offensive class, 1,171 were Direct and 1,267 were Indirect (52.0% Indirect).
  - Pretrained MARBERTv2 word-context cosine similarities: 0.9881 for `كلب` and 0.9883 for `عسل`.
  - L-HSAB pretrained-embedding results: Logistic Regression Macro-F1 0.8184; RBF SVM Macro-F1 0.8430; silhouette 0.0052; ARI -0.0028; seed 42 and an 80/20 stratified split were reported.
  - Translation similarity experiment: literal mean 0.9280; sarcastic/cultural mean 0.7674; difference 0.1606. This used only three examples per group.
  - MLMA cross-dataset analysis: 1,000 Direct, 1,000 Indirect, and 1,000 Not Offensive examples were used for the visualization. Reported FNR was 58.5% for Direct and 64.5% for Indirect, a 6.0 percentage-point gap.
- **Problems discovered:**
  1. The abstract says a 20,943-example corpus from three datasets was merged, but the body says full construction was reserved for SDP 2.
  2. The 20,943 total equals the sum of the *raw* L-HSAB (5,846), YouTube (11,097), and MPOLD (4,000) counts. It does not account for the reported removal of 92 L-HSAB duplicates, which alone would reduce that total to 20,851 before any other cleaning.
  3. The report alternates between four source datasets and “all seven datasets”; only four are named and documented.
  4. The report's main experiments and mapping are binary, while the current SDP 2 target is three-class. Only MLMA is reported to have Direct/Indirect annotations.
  5. Indirect offense is stated as 57.7% on page 5 but 52.0% elsewhere (1,267 / 2,438 = 52.0%).
  6. Table 3.1 gives raw L-HSAB counts of 2,196 Offensive and 3,650 Not, while later results use deduplicated counts of 2,178 and 3,576. The stages are not always clearly distinguished.
  7. On page 42, Table 4.5 and Figure 4.7 show different cosine-similarity matrices. The narrative values 0.5967 and 0.5421 match the table, not the heatmap.
  8. The translation setup says GPT-4o-mini produced translations, but Figure 4.5 presents Google Translate. The six-example similarity study is not an end-to-end classification baseline and cannot by itself prove the cause of a classification F1 drop.
  9. The report claims an eight-week SDP 2 timeline in one place and a 13-week schedule in another.
- **How we solved them:** No silent correction was made. Every inconsistency is listed in the assessment as an item requiring verification from the actual source files, notebooks, and datasets.
- **What changed:** The proposed SDP 2 plan now begins with provenance, schema, label, duplicate, and reproducibility audits before any merge or model training. Three-class label feasibility is treated as a research-design issue, not a simple remapping exercise.
- **What needs to happen next:** Team review and approval of the initial assessment. After approval, inventory the approximately 20,000 collected rows and their source schemas without changing any data.

## Step 002 - Read-only dataset and artifact inventory

- **Date:** 2026-10-02
- **What we did:** Inspected the read-only project `sources/` directory and searched the Downloads folder for likely dataset files, archives, notebooks, scripts, and SDP artifacts. Parsed the available L-HSAB file read-only to establish its format, schema, logical row count, and original label counts. Calculated SHA-256 hashes for the available dataset and final report.
- **Why we did it:** Confirm exactly what data and reproducibility artifacts are available before any label mapping, cleaning, duplicate analysis, or modeling.
- **Files/data used:** `<local-downloads>\L-HSAB.txt` and `<local-downloads>\COSC06-SDP1.pdf`. Filename and archive-directory listings in Downloads were inspected. Thirty-four top-level ZIP archives were listed without extraction.
- **Code or files created:** `DATA_INVENTORY.md`. Existing `PROJECT_LOG.md` and `DECISION_LOG.md` were updated. No dataset-derived file was created.
- **Decisions made:** Stop the inventory at the evidence boundary. Do not infer that unrelated files are project datasets and do not begin cleaning from L-HSAB alone.
- **Results and exact numbers:**
  - Project `sources/` contains 0 files.
  - One relevant dataset file was found: L-HSAB, 723,058 bytes, SHA-256 `3FC5E06AB624B47E404A0530388631C4894C323CA038E726CE6DD3D0E6A371E3`.
  - L-HSAB is valid UTF-8 tab-delimited text with columns `Tweet` and `Class`.
  - It contains 5,846 data rows plus one header row. Every logical row has exactly two fields.
  - Original labels: 3,650 `normal`, 1,728 `abusive`, and 468 `hate`. `abusive + hate = 2,196`.
  - The file has 5,851 physical lines because quoted text contains embedded line breaks; physical line count must not be used as the row count.
- **Problems discovered:** MLMA, YouTube Comments, MPOLD, any additional datasets, the approximately 20,000-row combined file, the reported 5,754-row deduplicated L-HSAB artifact, SDP 1 notebooks/code, split indices, embeddings, model files, raw predictions, and result files were not found.
- **How we solved them:** No substitute or reconstruction was attempted. The missing-artifact list and requested handoff package were documented explicitly.
- **What changed:** The next step cannot yet be the cross-dataset label audit. The source files must first be attached or placed in the project.
- **What needs to happen next:** Obtain all original dataset files plus available label documentation and SDP 1 experiment artifacts. Then repeat the inventory across the complete package before any transformation.

## Step 003 - Freeze the comparative evaluation protocol

- **Date:** 2026-10-03
- **What we did:** Audited `SDP2_Final_Project_Datasets.xlsx`, verified the final training and MLMA sheets, reproduced the 80/10/10 stratified split with seed 42, and created a fixed shared evaluation subset.
- **Why we did it:** Ensure that MARBERT, traditional ML, translation, ChatGPT, and Claude are compared using traceable examples and identical ground-truth labels.
- **Files/data used:** `Training_Master` (20,820 rows) and `MLMA_External_Test` (3,346 rows). Workbook SHA-256: `f7747ca8b5251bc085adcbd8f987ab18cf86a30c43b2bc3549ea9e2dafff7473`.
- **Code or files created:** `experiments/comparative_evaluation/prepare_protocol.py`, `evaluation.py`, `protocol.json`, and CSV manifests under `manifests/`.
- **Decisions made:** Primary metric is Macro F1. Seed is 42. The full MLMA set is used for local models. A cost-controlled common set contains 900 MLMA examples: 300 Direct Offensive, 300 Indirect Offensive, and 300 Not Offensive.
- **Results and exact numbers:** Training split 16,656; validation 2,082; internal test 2,082; external test 3,346; common comparison set 900. Exact normalized overlap between training and MLMA remains 0.
- **Problems discovered:** OpenAI and Anthropic API credentials are not present on the computer. Paid LLM calls cannot be run without credentials and an approved budget.
- **How we solved them:** Built the protocol independently of provider access. LLM runners will be resumable and will not fabricate unavailable results.
- **What changed:** The project now has a frozen, reproducible comparison population rather than ad hoc samples.
- **What needs to happen next:** Run local baselines, then translation, then provider evaluations when authorized.

## Step 004 - Traditional TF-IDF baselines

- **Date:** 2026-10-03
- **What we did:** Trained character TF-IDF Logistic Regression and Linear SVM on the fixed 16,656-row training split and evaluated them on the internal test, full MLMA, and shared 900-example subset.
- **Why we did it:** Establish inexpensive traditional baselines using exactly the same training data boundary as MARBERT.
- **Files/data used:** Frozen manifests from Step 003.
- **Code or files created:** `run_classical.py`; prediction CSVs, metric JSON files, configuration JSON, and `classical_summary.csv` under `outputs/`.
- **Decisions made:** Character-boundary n-grams 3-5, minimum document frequency 2, maximum 150,000 features, sublinear TF-IDF, balanced class weights, C=1.0, seed 42.
- **Results and exact numbers:** Logistic Regression Macro F1: 0.8188 internal, 0.6397 full MLMA, 0.6809 shared-900. Linear SVM Macro F1: 0.8354 internal, 0.6507 full MLMA, 0.6950 shared-900.
- **Problems discovered:** Both traditional models show a substantial external generalization decline.
- **How we solved them:** Preserved all row-level predictions for later direct/indirect and paired error analysis.
- **What changed:** Linear SVM is currently the strongest traditional baseline; no final winner has been declared.
- **What needs to happen next:** Run the translation baseline and generate detailed error tables.

## Step 005 - End-to-end translation baseline

- **Date:** 2026-10-03
- **What we did:** Translated the fixed 900 Arabic examples to English with `Helsinki-NLP/opus-mt-ar-en` and classified the translations with `cardiffnlp/twitter-roberta-base-offensive`.
- **Why we did it:** Test the proposed translation-based alternative as an actual classifier rather than using translation similarity as a proxy.
- **Files/data used:** `shared_eval_900.csv`: 300 Direct Offensive, 300 Indirect Offensive, and 300 Not Offensive rows.
- **Code or files created:** `run_translation_baseline.py`, row-level translation/prediction CSV, and metrics JSON.
- **Decisions made:** Deterministic greedy translation, batch size 32, maximum length 128, English classifier threshold 0.5.
- **Results and exact numbers:** Accuracy 0.4033; Macro F1 0.3530; NOT F1 0.1726; OFF F1 0.5334; TN 56; FP 244; FN 293; TP 307. Direct FNR 0.5700; Indirect FNR 0.4067. Runtime 421.99 seconds on CPU.
- **Problems discovered:** The pipeline strongly over-predicts Offensive on true Not Offensive items and misses many offensive items after translation. Its direct/indirect gap reverses direction, so it is not evidence that indirect offense is universally harder for every architecture.
- **How we solved them:** Preserved all translations and predictions for manual error inspection. No threshold adjustment was performed on the test set.
- **What changed:** Translation classification is now a measured weak baseline, not a hypothetical SDP1 claim.
- **What needs to happen next:** Compare the same 900 rows with MARBERT and LLMs.

## Step 006 - Same-example comparison and detailed MLMA error export

- **Date:** 2026-10-03
- **What we did:** Ran the saved MARBERTv2 Experiment 1 model on full MLMA and the shared 900 rows, enriched MLMA manifests with sentiment/directness/target/group metadata, and exported grouped error tables for every completed model.
- **Why we did it:** Verify the earlier MARBERT result from the saved application model and identify which indirect-offense categories cause errors.
- **Files/data used:** Saved local MARBERT model, full MLMA (3,346), and shared subset (900).
- **Code or files created:** `run_marbert_external.py`, `run_error_analysis.py`, MARBERT prediction/metric files, per-run error CSVs, and `error_analysis_by_group.csv`.
- **Decisions made:** Use the saved `NOT=0`, `OFF=1` mapping, max length 128, probability threshold 0.5, and no test-set threshold tuning.
- **Results and exact numbers:** Full MLMA MARBERT accuracy 0.7534 and Macro F1 0.7150, reproducing the prior reported result; 825 errors. Shared-900 MARBERT accuracy 0.7622, Macro F1 0.7406, OFF F1 0.8155, Direct FNR 0.1400, Indirect FNR 0.2833, gap 0.1433. Shared-900 errors: MARBERT 214, SVM 264, Logistic Regression 280, translation 537.
- **Problems discovered:** On full MLMA, MARBERT error rate is 44.32% for rows whose `group` is women and 43.98% for the gender target. Indirect Offensive error rate is 27.63%, versus 17.79% for Direct Offensive. Some tiny groups have high rates but cannot support stable conclusions.
- **How we solved them:** Saved group sizes alongside every error rate so small-sample categories are not overinterpreted.
- **What changed:** MARBERT is currently strongest among completed models on the identical shared subset: Macro F1 0.7406 versus SVM 0.6950, Logistic Regression 0.6809, and translation 0.3530.
- **What needs to happen next:** Run ChatGPT and Claude on the same 900 identifiers after API access and budget approval.

## Step 007 - ChatGPT and Claude evaluation runners

- **Date:** 2026-10-03
- **What we did:** Implemented identical zero-shot binary-classification prompting, strict OFF/NOT parsing, retries, per-row request IDs, raw-response retention, and resumable checkpoints for OpenAI and Anthropic APIs.
- **Why we did it:** Make the LLM comparison reproducible and prevent interrupted runs from repeating paid requests.
- **Files/data used:** Frozen shared 900-row manifest.
- **Code or files created:** `run_llm_evaluation.py` and comparative-evaluation README.
- **Decisions made:** Do not send requests or invent results without provider credentials. Keep the same prompt and evaluation examples across providers.
- **Results and exact numbers:** Safety tests completed for both providers; 0 API rows submitted because `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` are absent.
- **Problems discovered:** Actual ChatGPT and Claude results remain externally blocked by missing credentials and an unapproved paid-use budget.
- **How we solved them:** The runners exit before sending data and clearly report the missing variable. They are ready to resume when access is supplied.
- **What changed:** The engineering work for both LLM evaluations is complete; only authorized API execution remains.
- **What needs to happen next:** Team selects exact provider models and spending limit, then stores keys locally without placing secrets in notebooks, logs, or chat.

## Step 008 - Publication novelty review and proposal

- **Date:** 2026-10-03
- **What we did:** Reviewed recent Arabic and general harmful-language research on implicit/explicit offense taxonomies, multi-aspect and multi-task learning, context-aware detection, target classification, and counterfactual augmentation. Mapped these prior contributions against the project's measured indirect-offense gap.
- **Why we did it:** Avoid presenting an already established technique as novelty and identify a contribution that is useful, testable, and feasible for a four-student team.
- **Files/data used:** Existing project results plus recent papers and dataset documentation. No dataset row was changed.
- **Code or files created:** `NOVELTY_RESEARCH_PROPOSAL.md`.
- **Decisions made:** Recommend a single cohesive paper with two linked contributions: (1) an Arabic pragmatic minimal-pair contrast set with implicit-mechanism annotations and new pair-level metrics; (2) partial-label mechanism-aware contrastive MARBERT trained without fabricating missing directness labels.
- **Results and exact numbers:** The proposal is motivated by the existing full-MLMA MARBERT Direct FNR of 17.79%, Indirect FNR of 27.63%, and 9.84-point gap. Proposed resource size is 600 original examples plus 600 counterfactuals, with three judgments per pair and a 60-pair pilot.
- **Problems discovered:** Explicit/implicit Arabic datasets, Arabic multi-task learning, context-aware Arabic models, and general counterfactual harmful-language augmentation already exist. None of these concepts alone is a safe novelty claim.
- **How we solved them:** Narrowed the contribution to controlled Arabic pragmatic minimal pairs, identity-preserving edits, mechanism-specific evaluation, and masked partial-label contrastive training evaluated on untouched MLMA. All “first” claims remain prohibited until a systematic review is complete.
- **What changed:** The recommended research goal is no longer merely improving accuracy. It is measuring and reducing reliance on lexical shortcuts for hidden Arabic offense.
- **What needs to happen next:** Team approves the direction, then writes annotation guidelines and completes a 60-pair pilot with agreement analysis before model development.

## Step 009 - Prepare frozen comparative-evaluation package for Colab

- **Date:** 2026-10-04
- **What we did:** Audited the existing comparative-evaluation directory and created a clean, self-contained ZIP for transfer to Google Colab.
- **Why we did it:** Reproduce and freeze the original SDP2 comparisons in one environment without rebuilding the evaluation population or manually copying individual files.
- **Files/data used:** `experiments/comparative_evaluation/` containing 52 files (9.53 MB before packaging), including the frozen manifests and completed local-model outputs.
- **Code or files created:** `COLAB_START_HERE.txt` and `SDP2_Comparative_Evaluation_Colab_2026-10-04.zip` (2.61 MB, 46 archive entries; cache files excluded).
- **Decisions made:** Treat the manifests inside the ZIP as frozen inputs. The full Excel workbook is not required for this transfer because all five row-level manifests are included.
- **Results and exact numbers:** Verified archive presence of `train.csv` (16,656 rows), `validation.csv` (2,082), `internal_test.csv` (2,082), `mlma_full.csv` (3,346), `shared_eval_900.csv` (900), and all four evaluation runners. The shared subset remains 300 Direct Offensive, 300 Indirect Offensive, and 300 Not Offensive examples.
- **Problems discovered:** The fine-tuned MARBERT model weights are not part of this small comparison ZIP and will need a separate Colab integration step if MARBERT inference is rerun rather than using saved predictions.
- **How we solved them:** Kept evaluation code/data/results in a small independent archive and explicitly separated the large model-transfer step.
- **What changed:** The comparison work is now ready for a single-file Colab upload and verification.
- **What needs to happen next:** Upload and extract the ZIP in Colab, verify the manifests and fixed subset, then decide whether to upload the saved MARBERT model or reuse its frozen predictions for the first verification pass.

## Step 010 - Define the application multi-model comparison extension

- **Date:** 2026-10-04
- **What we did:** Defined the next application feature: users can select one of four models or run the same Arabic text through all four models.
- **Why we did it:** Turn the application into a transparent comparison demonstration rather than displaying only MARBERT predictions.
- **Files/data used:** Existing MARBERT application design and the frozen comparative-evaluation results.
- **Code or files created:** No implementation files changed at this stage; this step records the agreed design.
- **Decisions made:** Include MARBERTv2, Linear SVM, Logistic Regression, and the translation pipeline. Provide `Analyze with Selected Model` and `Compare All Models` controls. Load translation resources only when requested.
- **Results and exact numbers:** Current frozen shared-900 Macro F1 values to display are MARBERT 0.7406, Linear SVM 0.6950, Logistic Regression 0.6809, and translation 0.3530.
- **Problems discovered:** A prediction on new unlabeled text cannot be called an evaluation, and scores from SVM, Logistic Regression, MARBERT, and the translation pipeline are not automatically calibrated or directly comparable.
- **How we solved them:** Separate per-text predictions from benchmark results, label majority output as model agreement, and avoid declaring the majority vote correct without a supplied true label.
- **What changed:** The planned website scope now includes selectable and all-model comparison modes.
- **What needs to happen next:** Finish and freeze the Colab comparison, persist the trained classical pipelines, then implement and test the four-model interface.

## Step 011 - Correct translation-classifier label interpretation

- **Date:** 2026-10-04
- **What we did:** Re-ran the translation baseline in the visible Colab notebook and verified the English classifier's `id2label` mapping instead of relying on the earlier stored interpretation.
- **Why we did it:** The first clean notebook run produced the inverse confusion pattern of the previously recorded baseline, indicating a label-index problem that required authoritative verification.
- **Files/data used:** Frozen `shared_eval_900` subset; `Helsinki-NLP/opus-mt-ar-en`; `cardiffnlp/twitter-roberta-base-offensive`; official saved model configuration.
- **Code or files created:** Corrected notebook cell that discovers the offensive class from `id2label`; corrected Colab prediction and metric outputs under `/content/SDP2_Results`.
- **Decisions made:** Use the model configuration mapping `0 = non-offensive`, `1 = offensive`. Mark the earlier translation result (Macro F1 0.3530) invalid rather than silently deleting its history.
- **Results and exact numbers:** Correct shared-900 results: accuracy 0.5967; Macro F1 0.5955; NOT F1 0.5734; OFF F1 0.6175; TN 244; FP 56; FN 307; TP 293; Direct FNR 0.4300; Indirect FNR 0.5933; gap 0.1633. GPU runtime was 33.31 seconds in the corrected run.
- **Problems discovered:** The earlier run treated the non-offensive output as the offensive score, reversing all predictions and producing accuracy 0.4033 and Macro F1 0.3530.
- **How we solved them:** Read and validated `model.config.id2label` programmatically and required exactly one unambiguous offensive label before inference.
- **What changed:** The valid translation baseline is now Macro F1 0.5955, not 0.3530. All comparison summaries and website benchmark values must be updated.
- **What needs to happen next:** Preserve the corrected row-level outputs, revise final comparison tables, and never hard-code a classifier class index without checking its saved configuration.

## Step 012 - Confidence intervals and paired significance tests for four completed models

- **Date:** 2026-10-04
- **What we did:** Verified that Logistic Regression, Linear SVM, MARBERTv2, and the corrected translation baseline used the identical frozen 900 examples; calculated stratified bootstrap Macro-F1 intervals and exact paired McNemar tests with Holm correction.
- **Why we did it:** Quantify uncertainty and determine whether observed model differences reflect consistent paired prediction differences rather than only point-estimate variation.
- **Files/data used:** Row-level predictions for the four completed models on `shared_eval_900`; 300 examples from each offense type.
- **Code or files created:** Colab outputs `macro_f1_confidence_intervals.csv` and `paired_mcnemar_comparisons.csv` under `/content/SDP2_Results`.
- **Decisions made:** Use 2,000 offense-type-stratified bootstrap samples with seed 42 for Macro F1; use exact paired McNemar tests for correctness disagreements; control six pairwise tests with Holm adjustment.
- **Results and exact numbers:** Macro-F1 95% intervals: Logistic Regression 0.6809 [0.6508, 0.7081]; Linear SVM 0.6950 [0.6647, 0.7222]; MARBERTv2 0.7406 [0.7106, 0.7686]; translation 0.5955 [0.5662, 0.6247]. Holm-adjusted McNemar: Logistic vs SVM p=0.113344 (not significant); Logistic vs MARBERT p=0.000001; SVM vs MARBERT p=0.000137; every comparison with translation p<0.000001 after rounding.
- **Problems discovered:** Overlapping Macro-F1 confidence intervals alone do not establish paired significance, and McNemar evaluates paired correctness rather than Macro-F1 differences.
- **How we solved them:** Report the bootstrap intervals and paired McNemar tests as complementary analyses with their scopes stated explicitly.
- **What changed:** MARBERT's advantage over both traditional baselines is statistically supported on paired correctness; the difference between Logistic Regression and Linear SVM is not statistically significant at 0.05 after Holm correction.
- **What needs to happen next:** Add ChatGPT and Claude predictions, then rerun the same confidence-interval and paired-comparison cell for all completed approaches.

## Step 013 - Launch the Novelty 1 pragmatic minimal-pair annotation pilot

- **Date:** 2026-10-04
- **What we did:** Finalized the annotation protocol and pragmatic-mechanism codebook; selected 60 unique training-corpus originals; drafted 60 counterfactual partners; created reproducible blind-item and pair-review assignments for four students; and produced the coordinator workbook used to launch the pilot.
- **Why we did it:** Test whether Arabic indirect offense can be isolated through minimal pragmatic changes and validated reliably by humans before the proposed contrast set is used in training, evaluation, or publication claims.
- **Files/data used:** `SDP2_Final_Project_Datasets.xlsx`, sheet `Training_Master`. MLMA was explicitly excluded because it remains the untouched external evaluation dataset.
- **Code or files created:** `outputs/novelty1_pilot/Novelty1_60_Pair_Annotation_Pilot.xlsx`; reproducible preparation scripts and verification previews under `work/`.
- **Decisions made:** Balance the 60 originals equally across YouTube Comments, L-HSAB, and MPOLD; balance source labels at 30 OFF and 30 NOT; use six mechanisms with 10 pairs each; use a blind single-text phase followed by pair validation; assign every text and pair to three of four reviewers; require written adjudication; keep accepted pair members in the same future split.
- **Results and exact numbers:** 60 originals + 60 draft partners = 120 unique pilot texts. Source counts: YouTube 20, L-HSAB 20, MPOLD 20. Mechanism counts: 10 each for sarcasm/mock praise, rhetorical question, insinuation/presupposition, stereotype/generalization, metaphor/comparison, and coded/context-dependent reference. Phase A contains 360 response rows; Phase B contains 180 review rows. Each reviewer receives 90 Phase A items and 45 Phase B pairs. Every item/pair has exactly three reviewers. Pilot SHA-256: `f8bfb182cef609ae16f835236d5f0806f2cd53fd5e0e0b1b429383c805fbee0a`.
- **Problems discovered:** Generated counterfactuals can be unnatural, fail to preserve the topic/target, or express direct rather than indirect offense. A shared workbook can also compromise reviewer independence if students inspect the coordinator key or each other's responses.
- **How we solved them:** Marked every partner as `PENDING HUMAN VALIDATION`; added Phase B checks for label flip, minimality, target preservation, pragmatic isolation, and naturalness; required accept/revise/reject adjudication with reasons; and instructed the coordinator to distribute reviewer-specific rows before Phase A.
- **What changed:** Novelty 1 is no longer only a proposal. The 60-pair pilot is operational and frozen, but it is not yet a validated dataset.
- **What needs to happen next:** Assign A1-A4 to the four students, complete Phase A independently, freeze it, complete Phase B, adjudicate disagreements, and compute Krippendorff alpha plus pair acceptance and naturalness results.

## Step 014 - Integrate MARBERTv2 Experiment 5 into the local website

- **Date:** 2026-10-20
- **What we did:** Located the final Experiment 5 ZIP, inspected its contents, extracted it into a new application model directory, made it the default local classifier, repaired the training-compatible Arabic normalization literals, and updated the website's model/results explanation.
- **Why we did it:** Replace the older Experiment 1 application model with the selected unified-corpus model while preserving Experiment 1 for rollback and ensuring the website does not misstate evaluation evidence.
- **Files/data used:** `<local-downloads>\MARBERTv2_Experiment5_Final.zip`; the local Gradio application under `app_integration/arabic-offensive-classifier`.
- **Code or files created:** `models/marbertv2_experiment5/` containing `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `training_args.bin`, and enriched `model_metadata.json`. Updated `config.py`, `training_preprocessing.py`, `localization.py`, and the preprocessing version test.
- **Decisions made:** Keep Experiment 5 in a separate folder; use it as the default app model; retain binary mapping `0=NOT, 1=OFF`; identify it as `marbertv2-experiment5-unified-reproduction`; preserve the evaluation caveat that the held-out MLMA subset is not fully independent.
- **Results and exact numbers:** Model weights 651,395,072 bytes. Best validation Macro F1 0.9155545925. Complete held-out test: 7,159 rows, accuracy 0.9152, Macro F1 0.9143, NOT F1 0.9053, OFF F1 0.9233. Held-out MLMA subset: 334 rows, accuracy 0.7754, Macro F1 0.6931, NOT F1 0.5342, OFF F1 0.8521. Direct FNR 0.1282; indirect FNR 0.0952; gap -0.0330.
- **Problems discovered:** The uploaded metadata schema lacked fields required by the app, and the existing preprocessing source contained corrupted display encodings for Tatweel and Alef normalization.
- **How we solved them:** Added the required version, label, preprocessing, and evaluation metadata; represented Arabic normalization with explicit Unicode code points; verified offline model loading and mapping.
- **What changed:** The website now defaults to Experiment 5 and its Model & Results tab reports Experiment 5 rather than Experiment 1.
- **Verification:** 32 automated tests passed; 2 optional notebook-parity tests were skipped. The real model loaded offline on CPU with status `Model ready`, version `marbertv2-experiment5-unified-reproduction`, and device `cpu`.
- **What needs to happen next:** Run notebook-parity examples, visually inspect the live UI, and later add the planned multi-model selector/comparison interface.

## Step 015 - Diagnose the `كلب` lexical-shortcut failure

- **Date:** 2026-10-20
- **What we did:** Tested Experiment 5 on a controlled ten-sentence probe containing pet contexts, matched cat contexts, and explicit dog-based insults.
- **Why we did it:** A user observed that a neutral sentence containing `كلب` was classified as offensive; the probe separates a blanket keyword rule from unstable contextual behavior.
- **Files/data used:** The locally installed Experiment 5 model and its verified preprocessing/tokenizer.
- **Code or files created:** `work/diagnose_dog_shortcut.py`.
- **Decisions made:** Treat this as a model error and prospective hard-negative/contrastive-training case, not a website bug. Do not conceal it through a hand-written keyword exception.
- **Results and exact numbers:** `هذا كلب أليف جميل` = NOT (OFF probability 0.0428); `الكلب حيوان وفي ويحب صاحبه` = incorrect OFF (0.9735); `أخذت كلبي إلى الطبيب البيطري` = NOT (0.0829); `رأيت كلبا يلعب في الحديقة` = NOT (0.0079). Matched cat controls were NOT with OFF probabilities 0.0042–0.0124. Explicit insults `أنت كلب`, `يا كلب ابتعد عني`, and `تصرفك مثل الكلب` were OFF with probabilities 0.9983, 0.9987, and 0.9713.
- **Problems discovered:** Experiment 5 can make a highly confident false-positive prediction in an unambiguously non-offensive pet context. Confidence alone therefore does not guarantee correctness.
- **How we solved them:** Confirmed and bounded the behavior with minimal contextual probes; no model weights or labels were silently changed.
- **What changed:** Nothing in production inference. The failure is now a documented target for dataset audit and controlled model improvement.
- **What needs to happen next:** Build a larger lexical-context challenge set, audit training occurrences and labels for ambiguous words, then test hard-negative and contrastive-pair fine-tuning on a validation set that remains separate from the challenge test.

## Step 016 - Audit the MLMA Arabic label construction

- **Date:** 2026-10-21
- **What we did:** Compared the official 3,353-row MLMA Arabic release, the paper's published Table 2, the project's 3,346-row cleaned workbook, and the data-preparation notebook. Reconstructed the binary-label rule and traced every removed row.
- **Why we did it:** Establish exactly what `NOT`, `OFF`, `Direct Offensive`, and `Indirect Offensive` mean before reproducing the paper or comparing models.
- **Files/data used:** Official authors' GitHub CSV; matching Hugging Face release; `D19-1474.pdf`; `SDP2_Final_Preprocessed_Datasets.xlsx`; `SDP2_01_Data_Preparation.ipynb`.
- **Code or files created:** `audits/MLMA_LABEL_AUDIT.md`, `audits/mlma_label_audit_summary.csv`, and `audits/mlma_removed_rows.csv`.
- **Decisions made:** Use exact single-label `normal` as `NOT` and every other sentiment combination as `OFF`; retain released directness labels; never rewrite labels merely to reproduce the paper's Table 2 counts.
- **Results and exact numbers:** Official release: 3,353 rows = 915 NOT, 1,171 direct OFF, and 1,267 indirect OFF. Paper Table 2: 1,684 direct and 754 indirect, with the same 2,438 OFF total. Cleaned project copy: 3,346 rows = 914 NOT, 1,169 direct OFF, and 1,263 indirect OFF. Seven rows were removed through normalized-text duplicate/conflict handling.
- **Problems discovered:** The currently released annotations cannot reproduce the paper's direct/indirect distribution. The discrepancy is not caused by project cleaning because it already exists in the untouched official release.
- **How we solved them:** Preserved both sources as separate evidence, documented the discrepancy, and created row-level provenance for the seven cleaning removals.
- **What changed:** The MLMA label definition and dataset-version boundary are now frozen and auditable. No source annotations were modified.
- **What needs to happen next:** Reconstruct the paper's experimental protocol and split as closely as the available code/data allow, while labeling any unavoidable deviation.

## Step 017 - Reconstruct the MLMA paper experimental protocol

- **Date:** 2026-10-21
- **What we did:** Reconstructed the five paper tasks, six compared systems, neural architecture, reported hyperparameters, split/evaluation procedure, and all Arabic reference scores. Audited the current official repository for the implementation promised by the paper.
- **Why we did it:** Define what can genuinely be reproduced and prevent invalid comparisons between the paper's directness task and our separate binary offensive-detection task.
- **Files/data used:** `D19-1474.pdf`, its extracted text, and the official MLMA repository archive containing the English, French, and Arabic CSV releases.
- **Code or files created:** `audits/MLMA_PAPER_EXPERIMENT_PROTOCOL.md` and `audits/mlma_paper_arabic_reported_scores.csv`.
- **Decisions made:** Describe the next study as a faithful reconstruction rather than an exact replication; reproduce the historical tasks before introducing contextual transformers; keep paper-aligned and modern-extension evaluations separate.
- **Results and exact numbers:** The paper uses an 80/10/10 train/dev/test split; BOW logistic regression; one-layer BiLSTMs with hidden dimension 200; Sluice networks; Babylon multilingual embeddings; SGD with initial learning rate 0.1; Gaussian noise SD 2; imbalanced cross-stitch initialization; and macro/micro-F1. Thirty Arabic task/model score pairs were transcribed and verified from Tables 3-4.
- **Problems discovered:** An initial audit inspected the nested dataset ZIP rather than the complete repository and incorrectly concluded that code was absent. The complete repository contains the baseline and Sluice-network implementation. It still lacks original split manifests and exact run provenance, and contains important paper/code conflicts and evaluation quirks.
- **How we solved them:** Downloaded and inspected the full `master` repository, corrected the protocol, extracted executable defaults and README settings, and distinguished code-faithful, corrected, reconstructed, and modern-extension tracks.
- **What changed:** The project now has a defensible experimental boundary: five paper-aligned tasks for reconstruction and a separate NOT/OFF track for our modern classifier.
- **What needs to happen next:** Create, audit, and freeze the multilingual 80/10/10 split manifests before training any reconstructed baseline.

## Step 018 - Correct the MLMA repository-code audit

- **Date:** 2026-10-21
- **What we did:** Replaced the mistaken dataset-ZIP inventory with an audit of the full official `master` repository and inspected the preprocessing, baselines, runner, Sluice network, utilities, constants, README, and requirements.
- **Why we did it:** The user correctly identified the released code files, invalidating the earlier claim that only CSV data were public.
- **Files/data used:** Official GitHub `master` repository archive, SHA-256 `8CBD2E3DCB32CC98144DABCDBFCDD7DC60DF848F08F9346FD5B23C1221624E37`.
- **Code or files created:** Corrected `audits/MLMA_PAPER_EXPERIMENT_PROTOCOL.md`; downloaded `mlma_full_repo_master.zip` with an extracted read-only audit copy.
- **Decisions made:** Preserve three historical tracks: original code-faithful execution, corrected execution, and maintained-framework reconstruction. Never conceal implementation quirks when comparing with published scores.
- **Results and exact numbers:** The README example uses DyNet seed 123, 3 GPUs, one layer, hidden size 200, 2 subspaces, constraint weight 0.1, matrices 1/2, patience 3, Babylon embeddings, imbalanced initialization, and threshold 0.1. Unspecified runner defaults are 30 epochs, SGD, tanh, and noise sigma 0.2. Single-label LR uses TF-IDF with `C=1e5`; multilabel LR uses a classifier chain.
- **Problems discovered:** Paper noise sigma 2 conflicts with code/example sigma 0.2; split manifests are absent; baseline development data are unused; neural and baseline preprocessing differ; directness filtering is external; Python shuffle is not explicitly seeded; and macro-F1 appears to reuse the micro denominator.
- **How we solved them:** Added every issue to the protocol and required original plus corrected metric reporting, separately named configurations, and fixed manifests/seeds.
- **What changed:** The public-code availability statement is corrected. More of the historical experiment is now reproducible, but exact published-number replication remains uncertain.
- **What needs to happen next:** Freeze split manifests and build a minimal compatibility test for the released code before running baselines.

## Step 019 - Create and freeze multilingual MLMA split manifests

- **Date:** 2026-10-21
- **What we did:** Built one deterministic multilingual row assignment, derived 15 task-specific train/validation/test files, and independently audited totals, labels, hashes, missing data, reconstruction, and duplicate leakage.
- **Why we did it:** Every historical and modern model needs the same leakage-controlled evaluation population before training begins.
- **Files/data used:** Official released Arabic, English, and French MLMA CSVs, totaling 13,014 rows.
- **Code or files created:** `experiments/mlma_reproduction/create_frozen_splits.py`, `audit_frozen_splits.py`, `FROZEN_SPLIT_REPORT.md`, and the complete `splits_seed42/` artifact set.
- **Decisions made:** Use seed 42, one shared assignment, conservative normalized-text grouping, iterative multilabel stratification across all five tasks, and exclusion of exact single-`normal` rows only when deriving directness files.
- **Results and exact numbers:** Complete tasks: 10,412 train, 1,300 validation, 1,302 test. By language: Arabic 2,683/335/335; English 4,518/564/565; French 3,211/401/402. Directness: 8,600/1,014/1,003. All 50 multi-row duplicate groups are in training; all nine language/pairwise split-overlap checks equal zero. Mean frequent-label share deviation is 1.10 percentage points; all labels appear in training.
- **Problems discovered:** Early allocation objectives either overfilled validation/test or underrepresented frequent labels in training. A naive rare-first objective also concentrated duplicate groups in evaluation.
- **How we solved them:** Replaced the objective with capacity-constrained iterative multilabel stratification, audited the worst label deviations, and reran generation deterministically.
- **What changed:** The paper-reproduction comparison population is now frozen. Master manifest SHA-256: `B27428097D82504D4183759620C7B21C14190CA199597162B75981468C654678`.
- **Verification:** All hard audit checks passed; task hashes matched; deterministic regeneration produced the same hashes.
- **What needs to happen next:** Run the Majority, released code-faithful logistic-regression, and corrected logistic-regression baselines on these frozen files.

## Step 020 - Narrow the active reproduction scope to Arabic

- **Date:** 2026-10-21
- **What we did:** Made Arabic the only active language for model training and evaluation while retaining the complete multilingual manifests as provenance artifacts.
- **Why we did it:** The project is focused on Arabic offensive and hate-speech analysis; training English and French models would expand the scope without serving the primary research question.
- **Active Arabic split:** Complete four-task population: 2,683 train, 335 validation, 335 test. Directness population: 2,048 train, 194 validation, 196 test.
- **Consequences:** We can reproduce Arabic Majority, LR, STSL, and MTSL settings. STML and MTML require multiple languages and will be treated only as published literature references unless the scope changes later.
- **What needs to happen next:** Run Arabic-only Majority and Logistic Regression baselines on the frozen Arabic subsets.

## Step 021 - Run and verify Arabic classical baselines

- **Date:** 2026-10-21
- **What we did:** Ran historical released-compatible and corrected Majority/Logistic Regression baselines for all five Arabic MLMA tasks, saved row-level predictions, performed validation-only configuration selection for corrected LR, and independently recomputed every metric.
- **Why we did it:** Establish the first actual paper-reproduction results and a controlled classical comparison point for later Arabic neural models.
- **Files/data used:** Frozen seed-42 Arabic task files; official released cleaner and baseline configuration; published Arabic scores from Tables 3-4.
- **Code or files created:** `run_arabic_classical_baselines.py`, `audit_arabic_classical_results.py`, `ARABIC_CLASSICAL_RESULTS.md`, and `outputs/arabic_classical/` containing the summary, metadata, audit, and 20 prediction files.
- **Decisions made:** Represent the 2019 Majority baseline with its historical stratified DummyClassifier behavior; retain a separately named deterministic corrected majority; tune corrected LR only on validation Macro F1; never use test labels for selection.
- **Results and exact numbers:** Released-compatible LR Macro/Micro: directness 0.612/0.612; hostility 0.250/0.472; target attribute 0.367/0.513; target group 0.412/0.639; annotator sentiment 0.146/0.456. Corrected LR: 0.632/0.633; 0.389/0.487; 0.366/0.531; 0.414/0.612; 0.265/0.411 respectively.
- **Problems discovered:** The paper's `Majority` baseline is not literal majority voting under the released 2019 code; it depends on the then-default stratified dummy behavior. The historical environment is unpinned, and modern scikit-learn warns that `n_jobs=1` no longer affects LR.
- **How we solved them:** Recreated the historical stratified strategy explicitly with seed 42, clearly separated it from corrected deterministic majority, saved predictions, and audited metrics independently.
- **Verification:** 20 summary rows, 20 prediction files, 6,144 prediction rows, and 40 independently recomputed F1 values with zero mismatches. Summary SHA-256: `4ED2744714AB3A0F1BECD781AA26D7D5EC0EF81310CEF9ED42A24CED8A2AEA72`.
- **What changed:** The project now has evidence-backed Arabic classical reproduction results rather than only a plan.
- **What needs to happen next:** Implement and run the Arabic STSL one-layer BiLSTM baseline, keeping published, released-compatible, corrected, and modern results separate.

## Step 022 - Begin the Colab notebook conversion

- **Date:** 2026-10-21
- **What we did:** Created the first self-contained Colab notebook for the Arabic MLMA workflow: source-data loading, integrity checks, five-task construction, leakage-controlled frozen splitting, artifact hashing, and permanent Google Drive storage.
- **Why we did it:** The remaining neural experiments require Colab GPUs, while the complete workflow must remain reproducible after a Colab runtime closes.
- **Code or files created:** `notebooks/01_Arabic_MLMA_Data_and_Frozen_Splits.ipynb`.
- **Decisions made:** Convert the workflow into numbered notebooks in small stages; Notebook 1 performs preparation only and later notebooks must reuse its frozen Drive artifacts rather than regenerating splits.
- **Verification:** The notebook is valid notebook JSON with 18 cells and 8 code cells. It includes hard checks for 3,353 Arabic rows, 915 exact-normal rows, 2,438 directness-eligible rows, unique row IDs, nonempty text, and zero normalized-text-group overlap across splits.
- **What needs to happen next:** Run Notebook 1 in Colab and confirm its final audit. Then create Notebook 2 for the Arabic historical and corrected classical baselines.

## Step 023 - Verify Notebook 1 and create the classical-baseline notebook

- **Date:** 2026-10-21
- **What we did:** Confirmed the user-run final Notebook 1 audit and created the CPU-only Notebook 2 for all Arabic classical baseline experiments.
- **Verified Notebook 1 results:** 3,353 Arabic rows; 2,683 train, 335 validation, and 335 test; 2,438 directness rows; zero normalized-text overlap between every split pair.
- **Code or files created:** `notebooks/02_Arabic_MLMA_Classical_Baselines.ipynb`.
- **Notebook 2 scope:** Five MLMA tasks, four baseline variants per task, validation-only corrected-LR selection, paper-score comparison, 20 prediction files, an independent metric audit, and permanent Drive outputs.
- **Verification:** Notebook 2 is valid notebook JSON with 20 cells and 9 code cells. It has not yet been executed in Colab.
- **What needs to happen next:** Run Notebook 2 on a Colab CPU from top to bottom and verify that its final audit reports 20 results, 20 prediction files, and zero metric mismatches.

## Step 024 - Complete classical baselines and combine STSL/MTSL in Notebook 3

- **Date:** 2026-10-21
- **What we did:** Confirmed the Notebook 2 comparison output and created one combined GPU notebook for the Arabic STSL and MTSL BiLSTM reconstructions.
- **Code or files created:** `notebooks/03_Arabic_MLMA_STSL_and_MTSL_BiLSTM.ipynb`.
- **Decisions made:** Reduce notebook fragmentation by combining all paper-style Arabic neural baselines in one notebook; save every STSL checkpoint separately and the MTSL checkpoint permanently to Drive.
- **Notebook 3 scope:** Five independent STSL models, one shared-encoder/five-head MTSL model, validation Macro-F1 early stopping, validation-only multilabel threshold selection, ten row-level test outputs, and a combined comparison with the classical and published paper scores.
- **Scientific boundary:** This is a maintained PyTorch reconstruction with training-only vocabulary and 200-dimensional trainable embeddings. It is not an exact DyNet/Babylon rerun because the paper split and Babylon embedding artifact are unavailable.
- **Verification:** Notebook JSON is valid with 19 cells and 9 code cells; execution in Colab remains pending.

## Step 025 - Complete the final MARBERTv2 and analysis notebook

- **Date:** 2026-10-21
- **What we did:** Created the final combined Colab notebook for five-task MARBERTv2 fine-tuning, checkpoint recovery, audited predictions, comparison plots, and error analysis.
- **Code or files created:** `notebooks/04_MARBERTv2_Five_Tasks_and_Final_Analysis.ipynb`.
- **Design:** Five independent MARBERTv2 task models use the same frozen splits; single-label and multilabel losses are configured explicitly; multilabel thresholds are selected on validation only; completed tasks are skipped safely after verified Drive artifacts exist.
- **Final analysis:** Joins the best classical result, STSL, MTSL, and MARBERTv2 per task; creates a common Macro-F1 plot and row-level MARBERTv2 error inventory; records the scientific boundary separating the 71,585-row Experiment 5 binary study.
- **Verification:** Notebook JSON is valid with 21 cells and 10 code cells. Actual model execution remains pending in Colab because it requires a GPU and Hugging Face model download.

## Step 026 - Build the combined error, statistics, and novelty notebook

- **Date:** 2026-10-21
- **What we did:** Combined the next three post-training phases into one CPU-only Colab notebook using the saved row-level predictions from the classical, STSL, MTSL, and MARBERTv2 experiments.
- **Code or files created:** `notebooks/05_Error_Statistics_and_Novelty_Analysis.ipynb`.
- **Phase 1:** Independently aligns every model by `row_uid`, verifies 20 model/task scores, produces per-label precision/recall/F1, single-label confusion matrices, text-length analysis, and LR–MARBERT disagreement records.
- **Phase 2:** Produces 2,000-sample paired bootstrap Macro-F1 confidence intervals and 2,000-swap paired randomization tests for 15 prespecified comparisons, including Holm multiple-comparison correction.
- **Phase 3:** Constructs contextual-advantage and lexical-advantage candidate sets, token inventories, and a genuinely blinded human-review CSV with a separately saved answer key.
- **Scientific boundary:** Candidate names describe prediction outcomes, not causal mechanisms. Human review is required before claiming implicit reasoning, lexical shortcuts, dialect effects, or annotation ambiguity. Statistical intervals quantify test-sample uncertainty but not training-seed variation.
- **Verification:** Notebook JSON is valid with 28 cells and 12 code cells. Execution against Drive artifacts remains pending in Colab.

## Step 027 - Consolidate Drive artifacts and add three transformer baselines

- **Date:** 2026-10-22
- **What we did:** Updated all five Colab notebooks to minimize Drive file count and expanded the transformer experiment to AraBERT Twitter, XLM-R Base, and CAMeLBERT-DA alongside MARBERTv2.
- **Storage changes:** Notebook 1 saves one frozen master CSV and one manifest rather than 15 task CSVs. Notebook 2 saves one combined classical prediction table. Notebook 3 saves one combined neural prediction table and one bundled checkpoint file. Notebook 4 uses temporary runtime checkpoints and saves only consolidated transformer results. Notebook 5 consolidates analysis tables into one Excel workbook while retaining only the blinded review CSV, its separate key, essential figures, and the Markdown findings summary.
- **Compatibility changes:** Notebooks 2–4 derive every task/split from the single frozen master; Notebook 5 reads consolidated prediction tables and evaluates seven approaches across five tasks.
- **New transformer runs:** MARBERTv2, AraBERT Twitter, XLM-R Base, and CAMeLBERT-DA, for 20 transformer task runs total.
- **Statistical changes:** Notebook 5 now verifies 35 model/task results and runs 40 prespecified paired randomization comparisons with Holm correction.
- **Verification:** All five notebooks are valid JSON and every Python code cell passes AST syntax parsing after excluding Colab magic commands.

