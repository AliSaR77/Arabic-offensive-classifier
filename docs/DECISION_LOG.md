# SDP 2 Decision Log

Important methodological decisions are recorded here. Entries are append-only; superseded decisions remain visible.

## D-001 - Evidence status of SDP 1 claims

- **Date:** 2026-10-02
- **Decision:** Describe numerical results and completed work from the report as **reported in SDP 1** until the underlying notebooks, model identifiers, data snapshots, and outputs are reproduced or verified.
- **Alternatives considered:** (a) accept every statement in the final report as verified fact; (b) disregard the report entirely and restart; (c) use the report as evidence while clearly marking independent verification status.
- **Selected approach and why:** Option (c). It preserves useful prior work without assuming that a written claim proves that the exact pipeline or dataset artifact exists and is reproducible.
- **Consequences:** The first technical audit after plan approval must locate artifacts and attempt reproduction before SDP 1 numbers are used as formal baselines.

## D-002 - Dataset freeze during planning

- **Date:** 2026-10-02
- **Decision:** Do not open, transform, relabel, merge, deduplicate, or split dataset files during the initial report-assessment task.
- **Alternatives considered:** Begin auditing immediately; inspect filenames only; wait for the team's review.
- **Selected approach and why:** Wait for review, as explicitly requested by the user. Only the SDP 1 PDF and project documentation files were handled.
- **Consequences:** All dataset row counts remain user-reported until the next approved step.

## D-003 - Working target and unresolved label feasibility

- **Date:** 2026-10-02
- **Decision:** Plan for the current three-class target: Direct Offensive, Indirect Offensive, and Not Offensive. Do not assume that every original Offensive label can be mapped to Direct or Indirect.
- **Alternatives considered:** Continue the SDP 1 binary task; automatically treat all non-MLMA Offensive rows as Direct; infer Direct/Indirect with a model; create or obtain human directness annotations.
- **Selected approach and why:** Keep the three-class target but defer the mapping method until source-label semantics are audited. Automatic conversion would fabricate ground truth because the report identifies only MLMA as having explicit directness labels.
- **Consequences:** The team may need a human annotation study, a two-stage design, or separate binary-training and three-class-evaluation tracks.

## D-004 - Model-neutral comparison

- **Date:** 2026-10-02
- **Decision:** Do not treat MARBERT/MARBERTv2 as the expected winner. Define splits, metrics, prompts, and statistical tests before viewing final test results.
- **Alternatives considered:** Optimize around the SDP 1 expectation that fine-tuning should approach 0.92; use an explicitly model-neutral protocol.
- **Selected approach and why:** A model-neutral protocol supports a scientifically valid comparison among Arabic-native fine-tuning, translation-based classification, and general-purpose LLMs.
- **Consequences:** Conclusions will follow measured results, including uncertainty and per-class behavior, regardless of which model family performs best.

## D-005 - Documentation location

- **Date:** 2026-10-02
- **Decision:** Store project-generated logs and assessments at the workspace root and never modify files under `sources/`.
- **Alternatives considered:** Store logs in `sources/`; keep documentation only in chat; store it at the workspace root.
- **Selected approach and why:** Root-level files remain shareable with the team while respecting the read-only project-mirror rule for `sources/`.

## Pending decisions requiring team approval or data evidence

- Whether MLMA remains a completely external test set or contributes labeled training data.
- How Direct versus Indirect labels will be obtained for sources without directness annotations.
- Exact definition and annotation guide for Direct Offensive versus Indirect Offensive.
- Which Arabic-native models are in the mandatory comparison (MARBERT or MARBERTv2 only, or also AraBERT and CAMeL-BERT).
- Exact translation system and English classifier used for the end-to-end translation baseline.
- Exact ChatGPT/OpenAI and Claude model snapshots, prompting conditions, run count, and budget.
- Whether learning curves, sarcasm auxiliary features, and post-fine-tuning embedding geometry are core experiments or optional extensions.

## D-006 - Do not start with an incomplete source package

- **Date:** 2026-10-02
- **Decision:** Do not begin cleaning, label mapping, deduplication, merging, splitting, or modeling while only the raw L-HSAB file is available.
- **Alternatives considered:** (a) begin processing L-HSAB immediately; (b) reconstruct missing datasets from the report's counts; (c) wait for the original source package and audit all sources together.
- **Selected approach and why:** Option (c). Cross-dataset mapping and duplicate/conflict analysis require the original files and original labels. Beginning with one source would create a partial pipeline and could force incompatible decisions before the other schemas are known.
- **Evidence:** The project `sources/` folder is empty. The only relevant dataset located in Downloads is raw L-HSAB with 5,846 rows. The expected MLMA, YouTube Comments, MPOLD, additional sources, combined dataset, and SDP 1 experiment artifacts were not found.
- **Consequences:** The next executable project step is acquisition/attachment of the complete source package, followed by a repeated read-only inventory.

## D-007 - Fixed comparison population and primary metric

- **Date:** 2026-10-03
- **Decision:** Use Macro F1 as the primary metric. Evaluate local models on all 3,346 MLMA rows and compare every approach on a frozen 900-row MLMA subset containing 300 examples from each offense type, sampled with seed 42.
- **Alternatives considered:** Use all MLMA rows for every paid LLM; use different subsets per model; use an unbalanced random subset; use a balanced, fixed subset.
- **Selected approach and why:** The fixed balanced subset makes direct/indirect comparisons interpretable, keeps API cost bounded, and prevents models from being tested on different examples.
- **Consequences:** Full-MLMA and shared-subset results must be labeled separately. No result from one population may be directly substituted for the other.

## D-008 - Traditional baseline specification

- **Date:** 2026-10-03
- **Decision:** Use character-boundary TF-IDF n-grams (3-5) with both balanced Logistic Regression and balanced Linear SVM.
- **Alternatives considered:** Word-only TF-IDF; pretrained MARBERT embeddings as in SDP1; character TF-IDF; a large hyperparameter search.
- **Selected approach and why:** Character n-grams provide a transparent, reproducible baseline that tolerates Arabic spelling variation and does not use pretrained neural representations. A large search was avoided to reduce test-set tuning risk.
- **Consequences:** These models are true traditional baselines, not direct reproductions of the SDP1 pretrained-embedding classifiers.

## D-009 - Translation baseline specification

- **Date:** 2026-10-03
- **Decision:** Translate Arabic to English with `Helsinki-NLP/opus-mt-ar-en`, then classify with `cardiffnlp/twitter-roberta-base-offensive`. Use deterministic greedy decoding and the fixed shared 900-row subset.
- **Alternatives considered:** Google Translate API; an LLM translator; beam search; deterministic greedy decoding.
- **Selected approach and why:** Both selected models are public and locally reproducible. Greedy decoding avoids a paid translation API and reduced CPU runtime after four-beam decoding proved impractically slow.
- **Consequences:** This measures one explicit translation-based pipeline, not every possible translation system. Translation quality remains a possible source of classification error.

## D-010 - LLM execution boundary

- **Date:** 2026-10-03
- **Decision:** Build and validate ChatGPT/Claude evaluation code now, but make no paid API request until credentials, exact model IDs, and a spending limit are approved.
- **Alternatives considered:** Use untracked manual chats; fabricate placeholder outputs; silently use any available model alias; require pinned API experiments with raw outputs.
- **Selected approach and why:** Only pinned, logged API runs are scientifically reproducible. Credentials and charges require explicit user control.
- **Consequences:** LLM result tables remain incomplete until provider access is supplied. Existing local-model conclusions must not be presented as the final all-model comparison.

## D-011 - Publication novelty direction

- **Date:** 2026-10-03
- **Decision:** Focus the publication contribution on an Arabic pragmatic minimal-pair contrast set and a partial-label mechanism-aware contrastive MARBERT model.
- **Alternatives considered:** Generic three-class fine-tuning; adding sentiment features; ordinary multi-task learning; conversation-context concatenation; LLM-only classification; a controlled counterfactual benchmark linked to a mechanism-aware model.
- **Selected approach and why:** The first four alternatives already have close precedents or lack sufficient data. Controlled identity-preserving minimal pairs directly test hidden meaning, while partial-label training uses the existing large binary corpus plus a feasible new annotation subset without inventing labels.
- **Consequences:** MLMA remains external. Human annotation quality, pair-level split integrity, ablations, statistical testing, and careful literature claims become mandatory for the paper.

## D-012 - Transfer a self-contained frozen comparison package to Colab

- **Date:** 2026-10-04
- **Decision:** Transfer the scripts, frozen CSV manifests, configurations, and row-level outputs together in one ZIP; exclude only generated cache files. Transfer the large fine-tuned model separately when real inference is required.
- **Alternatives considered:** Recreate the split in Colab from Excel; upload scripts and CSV files individually; bundle the 600+ MB model with every comparison file; use one small self-contained evaluation package plus a separate model bundle.
- **Selected approach and why:** The small self-contained package preserves row identities and avoids accidental resampling, while separating the model prevents a slow or failed upload from blocking verification of the comparison protocol.
- **Consequences:** `shared_eval_900.csv` must not be regenerated or edited. Saved predictions can be audited immediately; rerunning MARBERT requires the separately saved Experiment 1 model.

## D-013 - Multi-model application comparison mode

- **Date:** 2026-10-04
- **Decision:** Extend the application with four selectable classifiers—MARBERTv2, TF-IDF + Linear SVM, TF-IDF + Logistic Regression, and the Arabic-to-English translation classifier—and provide both single-model analysis and a `Compare All Models` action.
- **Alternatives considered:** Show only MARBERT; force every request through all models; provide model selection only; provide both selection and comparison modes.
- **Selected approach and why:** Both modes support ordinary use and transparent research demonstration. MARBERT remains the default because it currently has the strongest shared-set Macro F1. The translation pipeline will be loaded on demand because it is slower and requires substantially more memory.
- **Consequences:** Per-input outputs will be described as predictions and model agreement, not ground-truth evaluation. Frozen benchmark metrics will be displayed separately from the current text's predictions. Confidence-like values from different model families will not be presented as directly comparable without calibration.

## D-014 - Translation baseline must use the classifier's saved label mapping

- **Date:** 2026-10-04
- **Decision:** Interpret `cardiffnlp/twitter-roberta-base-offensive` using its verified configuration (`0 = non-offensive`, `1 = offensive`) and treat the corrected Macro F1 of 0.5955 as the valid shared-900 result.
- **Alternatives considered:** Force reproduction of the earlier 0.3530 score; assume class 0 or class 1 without inspection; inspect the model configuration and correct the historical result.
- **Selected approach and why:** The model's saved configuration is authoritative. Scientific reproducibility requires correcting an earlier reversed-label evaluation even though it changes a previously reported result.
- **Consequences:** The earlier translation figures are retained only as an audit trail and must not appear in final conclusions. Future classifier integrations must validate `id2label` before converting logits to project labels.

## D-015 - Statistical comparison protocol

- **Date:** 2026-10-04
- **Decision:** Use 2,000 offense-type-stratified bootstrap replicates (seed 42) for Macro-F1 95% confidence intervals and exact paired McNemar tests with Holm adjustment for pairwise correctness comparisons.
- **Alternatives considered:** Compare point estimates only; infer significance from interval overlap; use unpaired tests; combine bootstrap uncertainty with paired exact correctness tests.
- **Selected approach and why:** All models predict the same examples, so paired testing is required. Stratification preserves the designed 300/300/300 evaluation composition during resampling, while Holm adjustment controls multiple pairwise comparisons.
- **Consequences:** McNemar conclusions apply to paired correctness, not directly to Macro-F1 differences. Both interval and test results must be reported with that distinction.

## D-016 - Protect MLMA from Novelty 1 development

- **Date:** 2026-10-04
- **Decision:** Select every Novelty 1 original from `Training_Master` and use zero MLMA examples.
- **Alternatives considered:** Use MLMA indirect-offense examples because they already include directness labels; reserve MLMA completely for external evaluation.
- **Selected approach and why:** Reserving MLMA prevents development feedback and counterfactual construction from contaminating the independent external test.
- **Consequences:** The pilot uses 20 originals from each of YouTube Comments, L-HSAB, and MPOLD; MLMA remains untouched.

## D-017 - Balanced and bidirectional 60-pair pilot

- **Date:** 2026-10-04
- **Decision:** Freeze 60 originals with 20 per training source, 30 OFF and 30 NOT anchors, and 10 pairs per each of six pragmatic mechanisms.
- **Alternatives considered:** Proportional source sampling; all NOT-to-OFF generation; unbalanced convenience sampling.
- **Selected approach and why:** Equal source and mechanism coverage supports interpretable analysis, while both edit directions reduce a simple generation-direction cue.
- **Consequences:** The pilot contains 120 texts and cannot be resampled after annotation begins without a new pilot version and checksum.

## D-018 - Two-stage blinded annotation

- **Date:** 2026-10-04
- **Decision:** Run blind single-text annotation before revealing pairs for minimal-pair review.
- **Alternatives considered:** Show both pair members immediately; ask only for pair-level decisions.
- **Selected approach and why:** Blind labels measure the perceived meaning of each text rather than whether reviewers can guess the editor's intended change.
- **Consequences:** Phase A must be frozen before Phase B begins; the coordinator key stays private during Phase A.

## D-019 - Three-reviewer balanced assignment

- **Date:** 2026-10-04
- **Decision:** Assign every text and pair to three of four students, excluding each student equally often.
- **Alternatives considered:** Two reviewers per item; all four reviewers per item.
- **Selected approach and why:** Three reviewers allow majority decisions and agreement measurement while keeping workload feasible and evenly distributed.
- **Consequences:** Each student receives 90 blind texts and 45 pair reviews; Phase A has 360 responses and Phase B has 180.

## D-020 - Counterfactuals remain drafts until adjudication

- **Date:** 2026-10-04
- **Decision:** Mark all generated partners as pending human validation and preserve the draft, reviews, revisions, and final decision separately.
- **Alternatives considered:** Treat intended counterfactual labels as ground truth; silently repair weak pairs.
- **Selected approach and why:** Naturalness, label flip, indirectness, and topic preservation cannot be guaranteed by generation alone.
- **Consequences:** Draft pairs may be accepted, revised, or rejected with written reasons; only adjudicated accepted pairs can enter later experiments.

## D-021 - Pilot reliability threshold and pair leakage rule

- **Date:** 2026-10-04
- **Decision:** Use Krippendorff alpha 0.67 as the minimum tentative proceed threshold and 0.80 as the reliability target; require at least 70% accepted pairs and median naturalness of at least 4; keep both members of every accepted pair in the same future split.
- **Alternatives considered:** Percent agreement only; no predefined threshold; split pair members independently.
- **Selected approach and why:** Predefined thresholds reduce outcome-driven decisions, and grouped splitting prevents a counterfactual partner from leaking near-identical wording across train and evaluation sets.
- **Consequences:** Low agreement triggers guideline revision or redesign rather than expansion; accepted pairs use `pair_id` as the grouping key.

## D-022 - Make Experiment 5 the application model without overwriting Experiment 1

- **Date:** 2026-10-20
- **Decision:** Install Experiment 5 under `models/marbertv2_experiment5`, point the default application configuration to it, and retain the old Experiment 1 folder unchanged for rollback.
- **Alternatives considered:** Overwrite the Experiment 1 directory; keep Experiment 1 active; switch models only through an undocumented environment variable.
- **Selected approach and why:** A separate versioned directory makes the active model explicit, preserves provenance, and allows a safe rollback without confusing weights from two experiments.
- **Consequences:** The application reports Experiment 5 results. Its 7,159-row held-out score is the main in-distribution result; its 334-row MLMA subset result must be described as held out but not fully independent because other MLMA rows participated in model development.

## D-023 - Correct lexical shortcuts through data and controlled training, not UI rules

- **Date:** 2026-10-20
- **Decision:** Do not add a website exception that automatically treats `كلب` as NOT in pet contexts. Diagnose ambiguous-token failures with contextual minimal pairs and correct them through audited labels, hard negatives, and controlled retraining.
- **Alternatives considered:** Hide the error with keyword rules; increase the global OFF threshold; document the error without improving the model.
- **Selected approach and why:** Keyword exceptions fail on genuine insults, while a global threshold cannot repair the observed 0.9735-confidence false positive without harming recall. Context-balanced examples directly target the learned shortcut.
- **Consequences:** The current website remains an honest view of Experiment 5. Any improved model must be compared against Experiment 5 on the frozen main test and on a separately frozen lexical-context challenge set.

## D-024 - Preserve the released MLMA labels and report the paper discrepancy

- **Date:** 2026-10-21
- **Decision:** Define binary `NOT` only as an exact single `normal` annotation; map every other sentiment annotation to `OFF`; use the released directness field without altering it; report the paper's Table 2 directness counts separately from counts reconstructed from the released CSV.
- **Alternatives considered:** Force the released rows into the paper's 1,684/754 directness distribution; use the cleaned 3,346-row project copy as though it were the paper's original data; ignore the discrepancy.
- **Selected approach and why:** The official GitHub and Hugging Face files agree with each other but not with Table 2. Changing labels without author-provided provenance would fabricate ground truth, while hiding the difference would make the reproduction misleading.
- **Consequences:** Exact paper-number replication may not be possible from the public release. Reproduction results will identify the data version used, and new experiments will use frozen duplicate-group-aware splits.

## D-025 - Treat the MLMA study as a faithful reconstruction plus modern extension

- **Date:** 2026-10-21
- **Decision:** Reconstruct the paper's five original annotation tasks and historical baselines first, then evaluate modern transformer models as a separate extension on the same frozen manifests.
- **Alternatives considered:** Call the work an exact replication; compare our NOT/OFF Macro F1 directly with the paper's directness F1; replace historical models with MARBERTv2 from the start.
- **Selected approach and why:** The public release lacks the original code, row-level splits, seed, and many training details. Moreover, directness and offensive detection are different targets. Separating reconstruction from extension keeps comparisons scientifically valid.
- **Consequences:** Reports will have distinct columns for published, reconstructed, and modern results. The primary split uses seed 42 with duplicate grouping, and five prespecified seeds quantify split/training uncertainty.

## D-026 - Preserve code-faithful and corrected MLMA reproduction tracks

- **Date:** 2026-10-21
- **Decision:** Evaluate the released implementation in a compatibility environment without silently modifying it, while also producing a corrected run with verified metrics, complete seeding, explicit directness filtering, and leakage-controlled manifests.
- **Alternatives considered:** Discard the old code and only reimplement it; silently repair its issues; treat README defaults as unquestionably identical to the paper runs.
- **Selected approach and why:** The public code is essential historical evidence, but it contains version-sensitive defaults, a paper/code noise mismatch, inconsistent preprocessing, and an apparent macro-F1 error. Parallel named tracks preserve both fidelity and scientific correctness.
- **Consequences:** Results tables will distinguish `Published`, `Released code-faithful`, `Corrected reproduction`, and `Modern extension`. Neither corrected nor modern scores will be presented as the original authors' scores.

## D-027 - Freeze the seed-42 leakage-controlled MLMA manifests

- **Date:** 2026-10-21
- **Decision:** Use the seed-42 manifests under `experiments/mlma_reproduction/splits_seed42/` as the permanent primary comparison split for all reconstructed and modern models.
- **Alternatives considered:** Random row-level splitting; using the project's cleaned Arabic-only split; allowing each model to generate its own split; attempting to infer the unavailable authors' split.
- **Selected approach and why:** A shared group-aware assignment prevents normalized-text leakage, preserves the official multilingual dataset, balances all five tasks jointly, and makes every comparison reproducible.
- **Consequences:** The test set is locked and may not guide training or hyperparameter selection. All 50 repeated-text groups reside in training, so validation and test contain only unique normalized-text groups. Any alternative split must be versioned separately and cannot replace the frozen primary results.

## D-028 - Restrict active experiments to Arabic

- **Date:** 2026-10-21
- **Decision:** Use only Arabic MLMA records for active training, validation, testing, model comparison, and error analysis.
- **Alternatives considered:** Reproduce all three languages; train multilingual systems but evaluate only Arabic.
- **Selected approach and why:** Arabic is the project's target language, and an Arabic-only scope is clearer, more feasible, and directly aligned with the existing MARBERTv2 work.
- **Consequences:** English and French artifacts remain available but inactive. STML and MTML cannot be rerun as Arabic-only models because multilingual training defines those settings; their paper scores will be literature context, not like-for-like experimental results.

## D-029 - Separate historical stratified Dummy from literal majority

- **Date:** 2026-10-21
- **Decision:** Label the released-code-compatible baseline as a historical stratified dummy and report a separate deterministic most-frequent/label-wise majority baseline.
- **Alternatives considered:** Call both systems `Majority`; use the current scikit-learn DummyClassifier default; omit the historical baseline.
- **Selected approach and why:** In the authors' 2019 environment, the unspecified DummyClassifier strategy was stratified. Its reconstructed scores closely match the paper, whereas a literal majority behaves very differently, especially for multilabel hostility.
- **Consequences:** Results remain historically interpretable without misleading readers about what the baseline predicts.

## D-030 - Select corrected LR settings on validation Macro F1

- **Date:** 2026-10-21
- **Decision:** Select corrected LR `C` and word n-gram range using only the frozen validation set; for multilabel tasks, also select one threshold per label on validation.
- **Alternatives considered:** Fix C=1 and bigrams for every task; tune on test; copy the released high-C setting into the corrected track.
- **Selected approach and why:** Validation-only selection is reproducible and aligns the model-selection objective with class-balanced Macro F1 without contaminating the test set.
- **Consequences:** Corrected LR is a controlled baseline rather than a guaranteed winner. All selected configurations and thresholds are stored with the results.

## D-031 - Convert the reproducible workflow into numbered Colab notebooks

- **Date:** 2026-10-21
- **Decision:** Use a sequence of focused Colab notebooks with permanent Google Drive outputs instead of one large notebook or transient `/content` artifacts.
- **Alternatives considered:** One monolithic notebook; continue using only local scripts; rebuild every result inside each training notebook.
- **Selected approach and why:** Numbered notebooks make each scientific stage understandable and independently auditable while Drive persistence prevents runtime loss.
- **Consequences:** Notebook 1 freezes the Arabic data and splits. Every later notebook must load those artifacts and must not create a new test split.

## D-032 - Combine Arabic STSL and MTSL reconstruction in one GPU notebook

- **Date:** 2026-10-21
- **Decision:** Train and evaluate all five STSL models and the Arabic MTSL model in one resumable Colab notebook.
- **Alternatives considered:** One notebook per task; separate STSL and MTSL notebooks; mixing the historical BiLSTM and modern transformer experiments in one very large notebook.
- **Selected approach and why:** STSL and MTSL share data preparation, vocabulary, metrics, and architecture, so combining them reduces repetition without obscuring the scientific distinction. Transformers remain separate because their tokenizer, optimization, checkpoints, and resource requirements are materially different.
- **Consequences:** The full workflow is reduced to four notebooks. Notebook 3 must clearly describe its results as a maintained-framework reconstruction rather than an exact rerun of the unavailable historical environment.

## D-033 - Treat lexical/contextual outcomes as review candidates, not mechanisms

- **Date:** 2026-10-21
- **Decision:** Define MARBERT-correct/LR-wrong cases as contextual-advantage candidates and LR-correct/MARBERT-wrong cases as lexical-advantage candidates, then require blinded human annotation before assigning linguistic explanations.
- **Alternatives considered:** Automatically label disagreements as contextual reasoning or lexical shortcuts; report only aggregate scores; inspect a convenience sample with visible model identities.
- **Selected approach and why:** Prediction correctness identifies where models differ but cannot establish why. Blinding model identity and separating the answer key reduces confirmation bias while preserving an auditable link to predictions.
- **Consequences:** Novelty claims will be based on annotated mechanisms and statistical evidence rather than model-performance narratives alone.

## D-034 - Consolidate Drive outputs and use temporary transformer checkpoints

- **Date:** 2026-10-22
- **Decision:** Preserve one master split file and consolidated prediction/result artifacts instead of per-task CSVs and permanent research-model checkpoint directories.
- **Alternatives considered:** Keep every intermediate and checkpoint file; manually clean Drive after every run; archive every transformer checkpoint.
- **Selected approach and why:** Consolidated tables preserve the evidence needed for audits and analysis while dramatically reducing clutter. Transformer comparison checkpoints are temporary because they are not deployment models; completed metrics and row-level predictions are persisted after every task for recovery.
- **Consequences:** Rerunning the revised notebooks removes only explicitly named legacy outputs after their consolidated replacement exists. The separate Experiment 5 deployment model remains untouched for the website.

