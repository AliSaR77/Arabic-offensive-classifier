# Run the website

Requires Python 3.10, 3.11 or 3.12 and the authorized model bundle (about 621 MiB).
Run every command from the repository root.

## 1. Create an environment and install

Windows (PowerShell):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r application/website/requirements.txt
```

Using `.venv\Scripts\python.exe` directly avoids the PowerShell execution-policy
block on `Activate.ps1`. To reproduce the final audited Windows environment,
use `requirements.lock` (Python 3.12.16, CPU PyTorch). For other platforms or
Python versions, use the supported ranges above.

Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r application/website/requirements.txt
```

## 2. Put the model bundle in place

The weights are not stored in Git. Either copy the authorized bundle to
`application/website/models/marbertv2_experiment5/` or fetch it:

```powershell
.venv\Scripts\python.exe scripts/download_model.py --from-dir "D:\path\to\MARBERTv2_Experiment5_Final"
.venv\Scripts\python.exe scripts/download_model.py --url "https://<approved-host>/marbertv2_experiment5.zip"
```

The script refuses to finish unless `model.safetensors` has the expected SHA-256
(see `RELEASE.md`). To keep the bundle elsewhere set `MODEL_DIR` to its folder.

The bundle folder must contain `config.json`, `model.safetensors`,
`model_metadata.json`, `tokenizer_config.json`, `tokenizer.json` and
`training_args.bin`.

## 3. Check, then start

```powershell
.venv\Scripts\python.exe scripts/validate_repository.py
.venv\Scripts\python.exe -m pytest -q application/website/tests --basetemp .pytest-tmp
.venv\Scripts\python.exe application/website/app.py
```

Expected: `36 passed, 2 skipped` (the two skipped tests need private files).
Open the address printed in the terminal, normally `http://127.0.0.1:7860`.
The first request after start-up is slow (about 10 s) while the model warms up;
later single sentences take roughly 60 ms on a CPU.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| The page says the model could not be activated | A bundle file is missing or the checksum differs. Run `scripts/download_model.py --from-dir <folder>` and read its message. |
| `python` prints nothing | `python` is the Windows Store stub. Use `.venv\Scripts\python.exe` as shown above. |
| `Activate.ps1 cannot be loaded` | Do not activate; call `.venv\Scripts\python.exe` directly. |
| `INTERNALERROR ... 'NodeId' object has no attribute '_str_cache'` | pytest 9 crashes on the original Python 3.10.0 release. Run `.venv\Scripts\python.exe -m pip install "pytest>=8.3,<9"` (the requirements file now pins this) or use Python 3.10.11 or newer. |
| `ModuleNotFoundError: training_preprocessing` | Use the final release; the file is tracked from `v1.0-final` onwards. |
