# SDP2: Arabic Offensive-Language Classification

## Overview

This repository contains the research materials for SDP2, a study of offensive-language classification in Arabic. The project addresses the difficulty of detecting offensive content across dialects, linguistic styles, target categories, and contextual forms of expression. It combines controlled fine-tuning experiments, contextual-representation analysis, reproduction of published experiments, and a deployable classification website.

The repository is intended to support transparent academic evaluation and reproducible research. It documents the experimental design, data preparation, model training, evaluation procedures, analysis notebooks, reported results, and application implementation.

## Research problem

Arabic offensive-language detection is challenging because Arabic social-media text is highly variable. Differences in dialect, spelling, code-switching, implicit meaning, target identity, and context can affect model performance. A model that performs well on one dataset or task may not generalize to another. This project therefore evaluates models using fixed training, validation, and test procedures and separates the experimental components so that each result can be inspected independently.

## What has been completed

The project includes:

- preparation and documentation of the Arabic research corpus;
- an expanded-corpus fine-tuning experiment with training, validation, testing, checkpoint selection, and final evaluation;
- a five-experiment MLMA fine-tuning and task-analysis notebook;
- contextual word-embedding analysis of Arabic model representations;
- reproduction and auditing of relevant paper experiments;
- result summaries and evaluation documentation;
- a website for interactive and batch offensive-language classification;
- reproducibility documentation covering data access, configurations, seeds, and limitations.

## Repository contents

### `fine_tuning/`

Contains the expanded-corpus training workflow and the five-experiment MLMA notebook, including training, validation, testing, checkpoint selection, and task-level evaluation.

### `contextual_embeddings/`

Contains the contextual-embedding analysis notebook and documentation of its inputs, outputs, analysis procedure, and interpretation limits.

### `paper_reproduction/`

Contains the fine-tuning notebook used for reproduction, the paper-experiment protocol, and label-audit documentation. Differences between the published paper and released data are documented rather than silently corrected.

### `website/`

Contains the application source code, preprocessing logic, configuration, tests, requirements, and validation documentation for the Arabic offensive-language classifier website. Model weights and secrets are kept outside the repository.

### `data/`

Contains dataset documentation and the clean corpus supplied for private supervisor evaluation. Provenance, access conditions, checksums, expected structure, and restrictions are documented separately from the notebooks.

## Reproducibility

Each experiment should be run using the documented environment, authorized data version, preprocessing configuration, split manifest, random seed, and model configuration. Results should be reported with the corresponding task definition and evaluation metric. Generated caches, temporary files, and unapproved model artifacts are excluded.

## Data and privacy

This repository is private and includes the clean corpus for supervisor evaluation. The corpus must not be redistributed or made public without confirming the applicable dataset licences and permissions. API keys, credentials, private annotations, and model weights must not be committed.

## Limitations

Results depend on the available data version, label definitions, split construction, model checkpoint, and preprocessing decisions. Embedding separation is representational evidence and should not be treated as proof of causal linguistic understanding.

## Contributions

Contributor information will be added after the team confirms responsibilities and GitHub accounts. Until then, `CONTRIBUTORS.md` is intentionally left blank.
