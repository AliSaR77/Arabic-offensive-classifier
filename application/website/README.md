# Arabic offensive-language classifier website

This directory contains the application used to demonstrate the Arabic offensive-language classifier. The general Experiment 5 classifier, two-branch research model, word tracing, and saved research evidence are intentionally presented as separate tabs.

## Contents

- `app.py` — application entry point.
- `model_service.py` — local model loading and inference.
- `research_service.py` — evidence search/export and contextual plots.
- `two_branch_service.py` — isolated five-word contextual branch and frozen fusion inference.
- `two_branch_artifacts/` — centroids and numeric fusion parameters reconstructed from Experiment 5.
- `build_two_branch_artifacts.py` — reproducibly rebuilds the small deployable artifacts.
- `prepare_word_trace_data.py` — reproducible evidence-table generation from the frozen corpus workbook.
- `research_data/` — sentence-level evidence and the two-reviewer contextual-lexicon template.
- `preprocessing.py` and `training_preprocessing.py` — text normalization and preprocessing.
- `batch_service.py` — CSV/XLSX validation, batch inference, and safe result export.
- `config.py` and `.env.example` — configuration and environment-variable examples.
- `tests/` — application and preprocessing tests.
- `requirements.txt` — Python dependencies.
- `VALIDATION.md` — validation evidence and known limitations.
- `diagnostics/diagnose_dog_shortcut.py` — a model sanity check for spurious dog-related lexical shortcuts.

## Setup and execution

Create a virtual environment, install `requirements.txt`, and configure the authorized local model directory using environment variables. From this directory, run:

```bash
python app.py
```

Model weights are intentionally kept outside the repository.

## Separate research modes

- **General classification** uses only the fine-tuned Experiment 5 sentence classifier.
- **Two-branch research model** activates contextual fusion only when one of five supported words is present; otherwise it explicitly falls back to the sentence result.
- **Word tracing** retrieves and visualizes evidence but never changes a prediction.

The two-branch component is a proof of concept based on 60 reviewed development examples and a 40-sentence constructed test set. It must not be described as a universal improvement.

## Security and privacy

Do not commit API keys, model weights, uploaded user data, or restricted corpus text. The application validates inputs, disables remote model code, and protects exported spreadsheets against formula injection.
