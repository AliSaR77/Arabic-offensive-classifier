# Comparative evaluation

This directory contains the frozen SDP2 comparison protocol and row-level outputs.

## Fixed data boundary

- Training corpus: 20,820 unique rows.
- Train/validation/internal test: 16,656 / 2,082 / 2,082, stratified with seed 42.
- External MLMA: 3,346 rows with zero exact normalized-text overlap.
- Shared paid-model subset: 900 rows, with 300 Direct Offensive, 300 Indirect Offensive, and 300 Not Offensive examples.
- Primary metric: Macro F1.

## Commands

Run from this directory with the project Python environment.

```powershell
python prepare_protocol.py
python run_classical.py
python run_translation_baseline.py
python run_llm_evaluation.py --provider openai --model gpt-5.6-luna
python run_llm_evaluation.py --provider anthropic --model claude-haiku-4-5-20251001
```

The LLM runners stop before making any request unless the matching environment variable exists. They save a checkpoint after each successful response and resume without repeating completed rows.

## Important

Do not compare a full-MLMA result directly with a shared-900 result without clearly stating the different populations. Never report an API result unless all requested rows completed and the raw response file is retained.
