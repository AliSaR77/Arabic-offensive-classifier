import json
from pathlib import Path


DOWNLOADS = Path(r"C:\Users\Alise\Downloads")
OUTPUT = Path("SDP2_MLMA_Clean_Reproduction.ipynb")

SOURCES = [
    DOWNLOADS / "01_Arabic_MLMA_Data_and_Frozen_Splits (1).ipynb",
    DOWNLOADS / "02_Arabic_MLMA_Classical_Baselines.ipynb",
    DOWNLOADS / "03_Arabic_MLMA_STSL_and_MTSL_BiLSTM.ipynb",
    DOWNLOADS / "04_MARBERTv2_Five_Tasks_and_Final_Analysis.ipynb",
    DOWNLOADS / "05_Error_Statistics_and_Novelty_Analysis.ipynb",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(True),
    }


INTRO = r"""# Arabic MLMA Five-Task Reproduction — Clean End-to-End Pipeline

This notebook consolidates the previous five-notebook workflow into one reproducible Colab file. It reconstructs the five Arabic MLMA prediction tasks using one frozen split manifest, compares classical, STSL BiLSTM, MTSL BiLSTM, and MARBERTv2 systems on identical test rows, and performs verified error, statistical, and novelty analyses.

## Scientific goal

The goal is to determine how different modelling approaches perform on the same Arabic MLMA examples across five annotation tasks, while preventing train/test leakage and avoiding comparisons across incompatible populations. The five tasks are directness, hostility type, target attribute, target group, and annotator sentiment. This pipeline is distinct from the separate 71,585-text binary OFF/NOT Experiment 5.

## Storage design

- Working files are written to `/content/sdp2_mlma_work`, not directly to Google Drive.
- Drive contains only the original `ar_dataset.csv`, one overwritten recovery archive, and one final-results archive.
- Training checkpoints remain temporary and are excluded from the recovery archive.
- After a disconnection, reconnect Drive and run the setup cell again; the latest recovery archive is restored automatically.

Run the notebook from top to bottom. A GPU runtime is required beginning with the neural-model phase.
"""

SETUP = r'''# One-time Colab setup and compact recovery system
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
import os, shutil, zipfile, json, time

DRIVE_HOME = Path('/content/drive/MyDrive/SDP2_MLMA_Clean')
DRIVE_HOME.mkdir(parents=True, exist_ok=True)
ROOT = Path('/content/sdp2_mlma_work')
RECOVERY_ZIP = DRIVE_HOME / 'mlma_recovery_latest.zip'
FINAL_ZIP = DRIVE_HOME / 'mlma_final_results.zip'

if RECOVERY_ZIP.exists() and not ROOT.exists():
    print('Restoring the latest recovery bundle...')
    with zipfile.ZipFile(RECOVERY_ZIP, 'r') as archive:
        archive.extractall('/content')

ROOT.mkdir(parents=True, exist_ok=True)

def save_recovery_bundle():
    """Overwrite one compact recovery file; omit temporary model checkpoints."""
    temp_zip = Path('/content/mlma_recovery_latest.zip')
    if temp_zip.exists():
        temp_zip.unlink()
    excluded_parts = {'checkpoints', '.cache', '__pycache__'}
    with zipfile.ZipFile(temp_zip, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in ROOT.rglob('*'):
            if path.is_file() and not excluded_parts.intersection(path.parts):
                archive.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    shutil.copy2(temp_zip, RECOVERY_ZIP)
    print(f'Recovery bundle updated: {RECOVERY_ZIP.name} ({RECOVERY_ZIP.stat().st_size/1e6:.1f} MB)')

print('Temporary workspace:', ROOT)
print('Compact Drive folder:', DRIVE_HOME)
'''

INSTALL = r'''# Install the complete fixed environment once
%pip -q install transformers==4.46.3 datasets==3.1.0 accelerate==1.1.1 scikit-learn==1.6.1
print('Environment ready. If Colab asks for a restart, restart once and rerun this setup section.')
'''

PHASES = [
    ("Phase 1 — Data audit and frozen splits", "Create and verify leakage-safe, seed-42 train/validation/test splits for all five tasks."),
    ("Phase 2 — Classical baselines", "Run the fixed classical reference models and save row-aligned predictions for later paired analysis."),
    ("Phase 3 — STSL and MTSL BiLSTM baselines", "Train the paper-style neural baselines on the exact same frozen splits."),
    ("Phase 4 — MARBERTv2 five-task fine-tuning", "Fine-tune the project’s primary Arabic social-media encoder independently for every task."),
    ("Phase 5 — Error statistics and novelty analysis", "Verify predictions, compute uncertainty and paired tests, and construct auditable human-review candidates."),
]

FINAL_EXPORT = r'''# Create one final downloadable results archive
import zipfile, shutil

temp_final = Path('/content/mlma_final_results.zip')
if temp_final.exists():
    temp_final.unlink()

include_roots = [ROOT/'frozen_splits_seed42', ROOT/'audits', ROOT/'results']
with zipfile.ZipFile(temp_final, 'w', zipfile.ZIP_DEFLATED) as archive:
    for base in include_roots:
        if not base.exists():
            continue
        for path in base.rglob('*'):
            if path.is_file() and 'checkpoints' not in path.parts:
                archive.write(path, path.relative_to(ROOT))

shutil.copy2(temp_final, FINAL_ZIP)
save_recovery_bundle()
print('FINAL PIPELINE EXPORT:', FINAL_ZIP)
print('Only the compact recovery and final-results archives are stored in Drive.')
'''


def transformed_source(cell_source, source_index):
    text = ''.join(cell_source)
    lines = []
    for line in text.splitlines(True):
        if 'from google.colab import drive' in line or 'drive.mount(' in line:
            continue
        if line.lstrip().startswith('%pip '):
            continue
        lines.append(line)
    text = ''.join(lines)
    text = text.replace("Path('/content/drive/MyDrive/SDP2_MLMA_Reproduction')", "ROOT")
    text = text.replace('Path("/content/drive/MyDrive/SDP2_MLMA_Reproduction")', 'ROOT')

    # Notebook 1 should use one stable Drive input but keep every generated artifact temporary.
    if source_index == 0:
        text = text.replace(
            'SOURCE_FILE = DATA_DIR / "ar_dataset.csv"',
            "SOURCE_FILE = DRIVE_HOME / 'ar_dataset.csv'",
        ).replace(
            "SOURCE_FILE = DATA_DIR / 'ar_dataset.csv'",
            "SOURCE_FILE = DRIVE_HOME / 'ar_dataset.csv'",
        )
        text = text.replace(
            'print("Uploaded file copied permanently to Google Drive.")',
            "print('Uploaded source saved once in the compact Drive folder.')",
        )

    # MARBERT task outputs are sufficient for analysis; multi-GB model folders stay temporary.
    if source_index == 3:
        text = text.replace(
            "if result_path.exists() and prediction_path.exists() and model_path.exists():",
            "if result_path.exists() and prediction_path.exists():",
        )
        text = text.replace(
            "test_frame.to_csv(prediction_path,index=False,encoding='utf-8-sig'); trainer.save_model(model_path); tokenizer.save_pretrained(model_path)",
            "test_frame.to_csv(prediction_path,index=False,encoding='utf-8-sig')",
        )
        text = text.replace(
            "'best_checkpoint':trainer.state.best_model_checkpoint,'best_validation_macro_f1':trainer.state.best_metric,",
            "'best_epoch_checkpoint':Path(trainer.state.best_model_checkpoint).name if trainer.state.best_model_checkpoint else None,'best_validation_macro_f1':trainer.state.best_metric,",
        )
        text = text.replace(
            "result_path.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8'); result_rows.append(row)\n    del trainer,model,datasets; gc.collect(); torch.cuda.empty_cache()",
            "result_path.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8'); result_rows.append(row)\n    shutil.rmtree(CHECKPOINTS/task, ignore_errors=True)\n    save_recovery_bundle()\n    del trainer,model,datasets; gc.collect(); torch.cuda.empty_cache()",
        )
    return text


cells = [md(INTRO), code(SETUP), code(INSTALL)]

for source_index, source_path in enumerate(SOURCES):
    notebook = json.loads(source_path.read_text(encoding='utf-8'))
    title, purpose = PHASES[source_index]
    cells.append(md(f"# {title}\n\n{purpose}\n"))
    for cell_index, cell in enumerate(notebook['cells']):
        # Replace each old notebook title and omit redundant environment-only cells.
        if cell_index == 0 and cell['cell_type'] == 'markdown':
            continue
        source = transformed_source(cell.get('source', []), source_index)
        if not source.strip():
            continue
        if cell['cell_type'] == 'markdown':
            cells.append(md(source))
        else:
            cells.append(code(source))
    cells.append(code("save_recovery_bundle()\nprint('Phase complete and recovery bundle refreshed.')\n"))

cells.extend([
    md("# Final compact export\n\nPackage all scientific results into one archive without temporary checkpoints or caches.\n"),
    code(FINAL_EXPORT),
    md("# Completion checklist\n\n- All five task splits pass the leakage and integrity audit.\n- Classical, STSL, MTSL, and MARBERTv2 predictions refer to identical frozen test identifiers.\n- Saved metrics are independently recomputed from row-level predictions.\n- Confidence intervals and prespecified paired tests are reported with the relevant task and model names.\n- Novelty candidates remain a human-review study, not an unsupported claim of contextual understanding.\n- The separate 71,585-text binary Experiment 5 is not ranked in the five-task MLMA leaderboard.\n"),
])

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
syntax_errors = []
for index, cell in enumerate(cells, start=1):
    if cell['cell_type'] != 'code':
        continue
    source = ''.join(cell['source'])
    checkable = '\n'.join(
        line for line in source.splitlines()
        if not line.lstrip().startswith(('%', '!'))
    )
    try:
        compile(checkable, f'cell_{index}', 'exec')
    except SyntaxError as error:
        syntax_errors.append((index, error.lineno, error.msg))
if syntax_errors:
    raise RuntimeError(f'Generated notebook has syntax errors: {syntax_errors}')
print(f'Created and syntax-checked {OUTPUT} with {len(cells)} cells')
