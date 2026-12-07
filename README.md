# Arabic Offensive Language Detection and Multi-Aspect Analysis

This repository contains the final reproducible research package for Khalifa University Senior Design Project 2, Group 6. The project studies Arabic offensive-language detection through two connected tracks:

1. A practical binary OFF/NOT classifier built from a seven-source Arabic corpus, followed by contextual-embedding analysis and a two-branch hidden-meaning proof of concept.
2. A controlled reconstruction and modern extension of the Arabic MLMA study across five tasks, historical baselines, four Arabic transformers, multi-task learning, and repeated random seeds.

The repository keeps training code, notebooks, frozen evaluation data, row-level results, figures, reports, the complete cleaned corpus, the final model checkpoint, and the local web application together. The large weight file is versioned with Git LFS; see [Data and model availability](#data-and-model-availability).

## What it looks like

A local, offline research tool: type a sentence, upload a CSV/XLSX file, or trace a word through the evidence corpus. It is decision support for a human reviewer, not an automatic moderator.

| Single text | Result | Two-branch research model |
| --- | --- | --- |
| ![Single Text input](docs/screenshots/01_single_text_input.png) | ![Result card](docs/screenshots/02_single_text_result.png) | ![Two-branch view](docs/screenshots/03_two_branch.png) |

| Word Trace | Batch Analysis |
| --- | --- |
| ![Word Trace](docs/screenshots/04_word_trace.png) | ![Batch Analysis](docs/screenshots/05_batch_analysis.png) |

**Known limits:** strong on data similar to the seven training sources (Macro F1 0.9166), much weaker on fully unseen text (0.7150 on external MLMA); the two-branch model covers five words only and is a proof of concept.

## Main results

| Study | Main result |
| --- | --- |
| Unified binary classifier | MARBERTv2 Experiment 5A reached 0.9166 Macro F1 on the internal seven-source test set. |
| External transfer | Experiment 1 reached 0.7150 Macro F1 on fully unseen MLMA; adding more data did not automatically improve transfer. |
| Full versus frozen encoder | Full fine-tuning reached 0.9130 Macro F1; the frozen encoder reached 0.7811 on the same rows. |
| Contextual geometry | Mean silhouette increased from 0.0395 to 0.5626 and mean ARI from 0.0440 to 0.6833 on 2,393 supported tokens. |
| Two-branch proof of concept | Accuracy increased from 82.5% for the sentence branch to 92.5% for the combined model on 40 newly written challenge examples. The set later informed design retention, so this is feasibility evidence, not an independent final claim. |
| MLMA modern encoders | No encoder won all five tasks; the best encoder depended on the task. |
| MLMA multi-task learning | Shared MARBERTv2 reduced four of five task means relative to separate single-task training. |
| Seed validation | Three seeds showed that conclusions based on a single run can be misleading. |

These results have different evidence boundaries. Internal, external, reconstructed-paper, and small proof-of-concept results must not be treated as one ranking.

## Repository map

| Path | Purpose |
| --- | --- |
| [`data/`](data/) | Dataset catalog, expected schemas, acquisition rules, and excluded-artifact inventory. |
| [`experiments/01_corpus_and_preprocessing/`](experiments/01_corpus_and_preprocessing/) | Seven-source corpus design, label mapping, duplicate control, and audits. |
| [`experiments/02_finetuning_corpus_study/`](experiments/02_finetuning_corpus_study/) | Five controlled MARBERTv2 corpus experiments. |
| [`experiments/03_full_vs_frozen_encoder/`](experiments/03_full_vs_frozen_encoder/) | Controlled encoder-freezing ablation. |
| [`experiments/04_contextual_embedding_analysis/`](experiments/04_contextual_embedding_analysis/) | Original versus fine-tuned contextual token geometry. |
| [`experiments/05_two_branch_hidden_meaning/`](experiments/05_two_branch_hidden_meaning/) | Manual review, centroids, context scoring, fusion, and untouched testing. |
| [`experiments/06_mlma_historical_reconstruction/`](experiments/06_mlma_historical_reconstruction/) | Frozen splits, majority/LR baselines, STSL, and MTSL BiLSTM reconstruction. |
| [`experiments/07_mlma_four_encoder_comparison/`](experiments/07_mlma_four_encoder_comparison/) | MARBERTv2, MARBERT, AraBERT-Twitter, and CAMeLBERT-DA. |
| [`experiments/08_mlma_multitask_marbertv2/`](experiments/08_mlma_multitask_marbertv2/) | One shared encoder with five task-specific heads. |
| [`experiments/09_mlma_multiseed_validation/`](experiments/09_mlma_multiseed_validation/) | Seeds 42, 43, and 44 with server scripts and summaries. |
| [`experiments/10_final_mlma_analysis/`](experiments/10_final_mlma_analysis/) | Final verified tables, figures, statistics, and paper-context comparisons. |
| [`application/website/`](application/website/) | Local single-text, batch, two-branch hidden-meaning, word-tracing, and evidence interface. |
| [`docs/`](docs/) | Final report, project notes, decision log, presentation, and animations. |
| [`project_information/`](project_information/) | Model card, reproducibility, validation, ethics, security, release inventory, and project history. |
| [`scripts/`](scripts/) | Repository validation and result-verification utilities. |

The authoritative submission package is in
[`docs/final_report/`](docs/final_report/). `COSC06-SDPII Final Report.pdf` is
the submitted 78-page report, and its editable Word source is stored beside it.
The submitted PDF SHA-256 is
`01DEB5D1704A2ADB1E6177D894E4715108B08DADC9FE98E16C1E59C4598FBA3A`.

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux or macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or 3.11 is recommended. GPU experiments require a compatible PyTorch and CUDA installation.

### 2. Validate the package

```bash
python scripts/verify_final_system.py
```

This single command checks repository structure and safety, compiles the Python
sources, and runs the website regression suite. The expected result is 36
passed tests and 2 intentionally skipped private-model integration tests.

### 3. Choose an experiment

Open the README inside the relevant experiment folder. Every experiment documents its purpose, inputs, exact entry point, saved outputs, result, and limitations.

### 4. Run the website

Step-by-step instructions and troubleshooting are in [`docs/RUN_THE_WEBSITE.md`](docs/RUN_THE_WEBSITE.md); the release record is [`RELEASE.md`](RELEASE.md).

The trained Experiment 5 model is already stored in the expected location. Run:

```bash
pip install -r application/website/requirements.txt
python application/website/app.py
```

## Recommended reproduction order

For the binary track:

1. Corpus and preprocessing
2. Five corpus experiments
3. Full versus frozen encoder
4. Contextual embeddings
5. Two-branch hidden-meaning proof of concept
6. Website

For the MLMA track:

1. Frozen splits and historical reconstruction
2. Four-encoder comparison
3. Shared five-head multi-task model
4. Multi-seed validation
5. Final consolidated analysis

## Data and model availability

The complete 71,585-row cleaned corpus is stored at
[`data/release/SDP2_All_Datasets_Clean_Corpus_v2_FIXED.xlsx`](data/release/SDP2_All_Datasets_Clean_Corpus_v2_FIXED.xlsx).
The final Experiment 5 checkpoint is stored at
[`application/website/models/marbertv2_experiment5/`](application/website/models/marbertv2_experiment5/),
with the 621.22 MiB `model.safetensors` file managed by Git LFS. A fresh clone
therefore requires Git LFS to retrieve the full checkpoint rather than its
small pointer file. The team confirms redistribution permission for these
evaluation and reproducibility artifacts.

See [`data/README.md`](data/README.md), the
[`model card`](project_information/MODEL_CARD.md), and the
[`reproducibility guide`](project_information/REPRODUCIBILITY.md).

## Responsible use

This is a research and decision-support system, not an automatic punishment or surveillance tool. A prediction must not be used as the sole basis for removing content, identifying a person, or reporting an account. Consequential use requires human verification, an appeal mechanism, privacy review, dialect-aware testing, and documented legal authority.

The complete safeguards are documented in
[`Ethics and Responsible Use`](project_information/ETHICS_AND_RESPONSIBLE_USE.md).

## Project team

- Ali Saleh Rais — Computer Engineering
- Yousuf Alhareeri — Computer Science
- Saif Ahmed Alkaabi — Computer Science
- Rashed Bin Azzan Alameri — Computer Science
- Supervisor: Dr. Andreas Henschel

Detailed roles are listed in [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

## Citation

If this repository is used in academic work, cite the project using [`CITATION.cff`](CITATION.cff) and cite the original datasets and pretrained models separately.

## License

Project-authored code is provided under the MIT License. Datasets, pretrained models, social-media text, and third-party artifacts retain their original licenses and terms.
