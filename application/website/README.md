# Arabic offensive-language classifier website

This directory contains the application used to demonstrate the Arabic offensive-language classifier. It supports interactive classification, bounded batch processing, sentence-level word tracing, minimal-pair comparison and local token attribution.

## Contents

- `app.py` — application entry point.
- `model_service.py` — local model loading and inference.
- `research_service.py` — evidence search/export, contextual plots, minimal pairs and attribution results.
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

## Security and privacy

Do not commit API keys, model weights, uploaded user data, or restricted corpus text. The application validates inputs, disables remote model code, and protects exported spreadsheets against formula injection.
