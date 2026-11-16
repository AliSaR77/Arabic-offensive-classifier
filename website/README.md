# Arabic offensive-language classifier

A local Python/Gradio research application with an Arabic RTL interface. It classifies Arabic text as `NOT` (غير مسيء) or `OFF` (مسيء), using only your fine-tuned MARBERTv2 sequence classifier. The exact training preprocessing is included and versioned; the large model weights remain local. The application starts without the model, displays **النموذج غير متوفر حالياً**, and disables both analysis buttons. Direct backend calls are also blocked. There are no production mocks, guessed preprocessing rules, remote prediction services, or base-model downloads.

## Quick start (Python 3.10–3.12)

Extract the project ZIP and open a terminal inside `arabic-offensive-classifier`.

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860. Installing dependencies requires internet; model inference is local and model loading is offline. If PowerShell restricts activation, use `.\.venv\Scripts\python.exe` instead of activating. On GPU machines install a PyTorch build appropriate to your CUDA version using the official PyTorch installer, then install the remaining requirements. No CUDA hardware is required to launch the unavailable-state UI.

## Files created

| File | Responsibility |
|---|---|
| `app.py` | Four Arabic tabs, RTL interface, input validation feedback, result card, confidence, reset, queued loading, batch preview/download |
| `config.py` | Typed environment settings and limit validation |
| `preprocessing.py` | Versioned, verified adapter to the exact notebook function; no normalization guessed |
| `training_preprocessing.py` | Exact preprocessing recovered from data-preparation notebook cells 17 and 21 |
| `model_service.py` | One-time loading, strict binary mapping, CPU/GPU selection, locked inference, softmax, local-only model/tokenizer |
| `batch_service.py` | CSV/XLSX validation, efficient batches, per-row errors, preserved order, export protection |
| `localization.py` | Arabic UI copy and unclassified example inputs |
| `assets/styles.css` | Responsive RTL styling, contrast, keyboard focus |
| `assets/arabic.js` | Arabic translations for Gradio framework controls |
| `requirements.txt`, `.env.example`, `.gitignore` | Dependencies, configuration reference, excluded local model/ZIP/text artifacts |
| `models/README.md` | Required model folder contents |
| `integration/*.example.json` | Metadata/reference templates, not real inference results |
| `tests/` | Mock-backed unit/UI tests and opt-in actual-model notebook parity checks |
| `pytest.ini`, `outputs/.gitkeep` | Test marker configuration and placeholder output directory |

## Install your downloaded 600 MB model locally

The remaining integration milestone is **install and verify the complete model**. The exact training preprocessing has already been recovered from `SDP2_01_Data_Preparation.ipynb` and installed as `training_preprocessing.py`. It does not require uploading the model ZIP to chat.

1. Extract your trusted model ZIP locally using your operating system's extraction tool. Inspect the archive before extracting; do not run included code automatically.
2. Locate the selected fine-tuned `final_model` directory. Copy its **contents**, not the enclosing ZIP or experiment directory, into:

```text
arabic-offensive-classifier/models/marbertv2_experiment1/
```

The resulting directory must directly contain `config.json`, `tokenizer_config.json`, saved tokenizer files (`tokenizer.json` and/or `vocab.txt`, plus accompanying files), and `model.safetensors` or safetensors shards plus `model.safetensors.index.json`. Retain all saved tokenizer files. Only safetensors weights are accepted. If your trusted notebook exported only `pytorch_model.bin`, re-export its loaded model using `model.save_pretrained(final_model_dir, safe_serialization=True)`, and save the tokenizer with `tokenizer.save_pretrained(final_model_dir)`. This application does not convert unknown pickle files or execute model-supplied Python.

3. Inspect `config.json`. Its saved `id2label` must be `{"0":"NOT","1":"OFF"}`. If present, `label2id` must be `{"NOT":0,"OFF":1}`. Generic `LABEL_0`/`LABEL_1`, reversed or inconsistent labels cause startup rejection. Do not merely rename labels until you have verified their training semantics in the notebook.
4. Keep the bundled `training_preprocessing.py` unchanged for Experiment 1. It exposes `preprocess_text(text)` and `PREPROCESSING_VERSION = "sdp2-exp1-tweet-model-v1"`. Its exact order is: case-insensitive `@user`/`@url` placeholder replacement, whitespace cleanup, diacritic removal, Tatweel removal, Alef-variant normalization, and final whitespace cleanup. No stemming, emoji removal, or extra normalization is added.

5. Keep the bundled `model_metadata.json` in the model folder. It matches preprocessing version `sdp2-exp1-tweet-model-v1`, `max_length: 128`, and the verified training mapping `0=NOT`, `1=OFF`.
6. Set configuration only if overriding the defaults. `.env.example` is documentation; **.env files are not automatically loaded**.

Windows PowerShell:

```powershell
$env:MODEL_DIR = (Resolve-Path '.\models\marbertv2_experiment1').Path
$env:PREPROCESSING_MODULE = 'training_preprocessing'
$env:PREPROCESSING_VERIFIED = 'true'
$env:DEVICE = 'cpu'
python app.py
```

Linux/macOS:

```bash
export MODEL_DIR="$(pwd)/models/marbertv2_experiment1"
export PREPROCESSING_MODULE=training_preprocessing
export PREPROCESSING_VERIFIED=true
export DEVICE=cpu
python app.py
```

The bundled preprocessing has been verified against the data-preparation notebook, so `PREPROCESSING_VERIFIED` defaults to `true`. Set it to `false` to disable classification deliberately. The default MODEL_DIR already points to the recommended folder. Restart after replacing model files or configuration: loading is attempted once per service instance, including failed attempts. No automatic reload/download occurs.

## Tests and notebook parity

Without a model:

```bash
python -m pytest -q -m "not integration"
```

Mocks live only in `tests/`. They validate UI wiring, unavailable state, preprocessing adapter behavior, labels, inputs, probability validation, CPU selection and batch handling. They do **not** certify actual normalization, tokenizer behavior, weights or model quality.

Generate a real `integration/notebook_reference.json` from the notebook. Use the shape in `integration/notebook_reference.example.json`, replacing every placeholder with actual notebook outputs. Include at least one known `NOT` and one known `OFF`, plus cases covering diacritics, Alef variants, Tatweel, mentions, URLs, emoji/hashtags, mixed language and long text. For each case export raw `text`, exact `processed_text`, tokenizer `input_ids` with truncation at 128, predicted class and both softmax probabilities. Do not reuse example probabilities. Match evaluation mode, model checkpoint, tokenizer and preprocessing. Check no padding/extra special-token defaults differ.

After model/preprocessing configuration above, run CPU integration:

PowerShell:

```powershell
$env:RUN_MODEL_INTEGRATION = '1'
$env:DEVICE = 'cpu'
$env:NOTEBOOK_REFERENCE = 'integration/notebook_reference.json'
python -m pytest -q -m integration
```

Linux/macOS:

```bash
RUN_MODEL_INTEGRATION=1 DEVICE=cpu NOTEBOOK_REFERENCE=integration/notebook_reference.json python -m pytest -q -m integration
```

On a CUDA-enabled machine, repeat with `DEVICE=cuda`. An explicitly requested unavailable CUDA device fails rather than pretending to validate GPU behavior. For normal operation use `DEVICE=auto`, which selects CUDA when available and CPU otherwise. Tests compare exact preprocessing and token IDs, valid labels, both probabilities within 1e-4, repeatability within 1e-6 and batched/notebook results. Small device differences are possible; investigate failed parity rather than changing notebook references to fit the application. GPU checks cannot be certified on CPU-only hardware.

### Pending integration checklist

- [ ] Real selected fine-tuned safetensors bundle copied into MODEL_DIR
- [ ] Saved tokenizer loads locally with expected input IDs
- [ ] Saved NOT/OFF semantics verified against training (not renamed by guess)
- [x] Exact notebook preprocessing installed and version matched to metadata
- [ ] Normalization/placeholder test cases exported from notebook
- [ ] Single and batch predictions match notebook examples of both labels
- [ ] CPU integration passes
- [ ] GPU integration passes on actual CUDA hardware
- [ ] Local UI results and batch CSV download checked with the real model

## Interface and batch processing

Tabs: single text, batch file, model background, explanation. The entire app presentation is Arabic; file names, model identifiers, original input and uploaded column names retain their original spelling. Both probabilities and predicted-class confidence are displayed. The low-confidence threshold defaults to 0.65 and is a review aid, **not** a calibrated decision threshold. The binary decision uses argmax, not a custom threshold. Up to 128 tokenizer tokens are used; longer texts may be truncated.

CSV: UTF-8/UTF-8 BOM, a header row and a selected text column. XLSX: first worksheet, unique nonempty string headers. Uploaded CSV strings (including identifiers with leading zeros) are preserved; invalid/blank/oversize text rows get an error without reordering. Original columns are retained; colliding result names are rejected. Added export columns:
`model_prediction`, `not_probability`, `off_probability`, `model_confidence`, `low_confidence`, `processed_text`, `model_version`, `processing_error`.

The preview displays Arabic result headings and up to 30 rows. Download is UTF-8 BOM CSV with all rows. The export intentionally prefixes an apostrophe to cells/headers that could execute spreadsheet formulas (`=`, `+`, `-`, `@`, including leading whitespace). Original values remain intact in memory, but those exported cells change for safety. CSV export does not preserve XLSX styles or formulas as executable workbook objects. XLSX formulas are never executed by the application. Row/file limits apply; the application is a bounded research tool, not an unbounded spreadsheet conversion service.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| MODEL_DIR | project/models/marbertv2_experiment1 | Local extracted bundle |
| PREPROCESSING_MODULE | training_preprocessing | Trusted notebook preprocessing module |
| PREPROCESSING_VERIFIED | true | Verified notebook preprocessing gate; set false to disable |
| DEVICE | auto | auto/cpu/cuda |
| MAX_CHARS | 5000 | Per-text character cap |
| MAX_ROWS | 1000 | Batch row cap |
| MAX_FILE_MB | 10 | Per-upload limit |
| BATCH_SIZE | 16 | Inference mini-batch size |
| LOW_CONFIDENCE_THRESHOLD | 0.65 | Human-review warning threshold |
| HOST / PORT | 127.0.0.1 / 7860 | Local listening address |

Metadata owns the model and preprocessing versions. Maximum token length is fixed at 128 for training compatibility, checked against metadata. Gradio request queue uses one concurrent worker and up to 20 queued jobs. The inference lock protects the shared model.

## Model background and limitations

The supplied project specification reports 20,820 examples: NOT 13,293; OFF 7,527. Sources: L-HSAB, Arabic YouTube and MPOLD. Stratified source/class split with seed 42: 16,656 train / 2,082 validation / 2,082 test; best checkpoint epoch 2. Reported internal accuracy 89.48%, Macro F1 88.67%, NOT F1 91.70%, OFF F1 85.64%; confusion matrix TN=1210, FP=120, FN=99, TP=653. Reported external MLMA accuracy 75.34%, Macro F1 about 71.50%, direct recall 82.21%, indirect recall 72.37%, FNR gap 9.84 percentage points. These are provided research results, **not independently verified by this scaffold**. The baseline is not necessarily the final model.

External domain/annotation shift lowers performance. Dialects differ; indirect offense is harder. Direct/indirect labels are evaluation subgroups, not deployment outputs. Softmax confidence is not certainty and may be uncalibrated. Human review is necessary in high-impact contexts; do not rely on predictions alone for punishment, censorship, employment, education, legal or disciplinary decisions.

## Privacy and security

No app text logs, user-text database, automatic feedback storage or permanent exports are created. Inference is local to the running application server; with remote hosting, text travels to that server. Gradio stores uploaded/generated files temporarily for downloads; its cache cleanup runs every five minutes and removes registered files older than an hour. Empty temporary directories may remain. Active Python state and OS/browser/network layers may retain data during use; this is not a forensic erasure guarantee. Do not enable external access/request logging that captures text. Anonymous Gradio/Hugging Face telemetry is disabled.

Only local saved model/tokenizer files are loaded with remote code disabled; safetensors are required. No archive extraction endpoint, eval, model hot-swap or user-supplied code execution exists. Displayed warnings are escaped, and processed text is shown in plain text controls. CSV formula export is neutralized. Batch type/size/row checks apply; launch upload limit is set in bytes. Models and ZIPs are gitignored. `.gitignore` does not remove already tracked files: audit before committing.

## Replace or roll back a model

Put a compatible binary bundle and its exact preprocessing/metadata in a new local folder, run the notebook parity tests, change MODEL_DIR (and preprocessing module as needed), restart, then test the UI. Keep the old directory to roll back by restoring the previous configuration and restarting. New model semantics or directness require a separately evaluated component; no directness predictor is shipped.

## Colab and later server operation

Colab is a remote machine, so its model must be copied there (e.g. your own Drive mount); a Windows model path cannot be accessed directly. Extract/copy trusted files yourself, install requirements, change into the project directory, set environment variables in `os.environ`, then run:

```python
from app import create_app
create_app().queue(default_concurrency_limit=1, max_size=20).launch(
    inline=True, share=False, show_api=False, show_error=False,
    max_file_size="10mb"
)
```

This scaffold defaults to **no public sharing**. Colab notebook proxy/inline behavior depends on the notebook environment; a public Gradio share link is not required or enabled by this project. Cloud deployment is outside the current deliverable. For a future private server, provide authentication/TLS and request limits, set HOST appropriately, use a process supervisor, and retain a local MODEL_DIR. No optional FastAPI backend is implemented.

## Troubleshooting

- Unavailable message: check directory existence, actual fine-tuned weights, saved tokenizer, metadata, label semantics, preprocessing module/version and verification flag; restart.
- Generic labels: verify training mapping rather than guessing class names.
- Missing preprocessing: UI remains usable for inspection, classification stays disabled.
- Missing safetensors: export from your trusted training environment, not an unknown pickle.
- CUDA failure: use CPU or install a matching CUDA-enabled PyTorch build.
- Dependency/proxy error: install requirements in a clean virtual environment; SOCKS proxy environments may need `httpx[socks]`.
- Port busy: set PORT to a free port.
- Batch rejected: check extension, UTF-8 encoding, unique headers, row/file limits and output-column collisions.

## Validation supplied with this package

See `VALIDATION.md`. Actual model loading, CPU/GPU inference, preprocessing normalization and notebook parity remain pending until the real bundle/function/reference outputs are installed.
