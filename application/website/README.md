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

## Required private model bundle

Quick run guide: [`docs/RUN_THE_WEBSITE.md`](../../docs/RUN_THE_WEBSITE.md). A bundle can be copied in and checksum-verified with `python scripts/download_model.py --from-dir <folder>`.

The 621.22 MiB Experiment 5 weight file is intentionally excluded from GitHub.
Obtain the authorized `MARBERTv2_Experiment5_Final` bundle from the team’s
approved private storage. The expected default folder is:

```text
application/website/models/marbertv2_experiment5/
```

It must contain:

```text
config.json
model.safetensors
model_metadata.json
tokenizer_config.json
tokenizer.json
training_args.bin
```

The verified SHA-256 checksum of `model.safetensors` is:

```text
E39E6368957AA3F7471110192AAFC667C1BC2AA9F6F6934E419C1ED37909DC24
```

On Windows, verify the downloaded file before the demonstration:

```powershell
Get-FileHash -Algorithm SHA256 .\models\marbertv2_experiment5\model.safetensors
```

If the model is stored elsewhere, set `MODEL_DIR` to its absolute directory.
The remaining configuration variables and safe defaults are documented in
`.env.example`. Never commit the private weights or restricted corpus files.

## Setup, validation, and execution

From the repository root, create an environment and install the pinned website
requirements:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r application/website/requirements.txt
```

Validate the repository and website before a demonstration:

```powershell
python scripts/validate_repository.py
python -m pytest -q application/website/tests --basetemp .pytest-tmp
```

The expected validated result is `36 passed, 2 skipped`. The two skipped tests
require private integration artifacts and are intentionally opt-in. Then launch
the website from the repository root:

```bash
python application/website/app.py
```

The terminal prints the local address, normally `http://127.0.0.1:7860`. A
successful startup must show that the model bundle and two-branch artifacts are
ready before the live demonstration begins.

For a complete private-model check, including saved-output parity, a 1,000-row
sustained batch, context activation, and fallback behavior, run:

```powershell
python scripts/demo_preflight.py --model-dir "C:\path\to\MARBERTv2_Experiment5_Final" --device cpu
```

## Separate research modes

- **General classification** uses only the fine-tuned Experiment 5 sentence classifier.
- **Two-branch research model** activates contextual fusion only when one of five supported words is present; otherwise it explicitly falls back to the sentence result.
- **Word tracing** retrieves and visualizes evidence but never changes a prediction.

The two-branch component is a proof of concept based on 60 reviewed development examples and a 40-sentence constructed test set. It must not be described as a universal improvement.

## Security and privacy

Do not commit API keys, model weights, uploaded user data, or restricted corpus text. The application validates inputs, disables remote model code, and protects exported spreadsheets against formula injection.
