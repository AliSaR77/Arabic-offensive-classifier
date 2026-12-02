# Experiment 09: Multi-Seed Validation

## Purpose

Check whether the four-encoder conclusions are stable or are artifacts of one random initialization.

## Design

- Four encoders
- Five tasks
- Three seeds: 42, 43, and 44
- Sixty completed single-task runs
- Identical frozen test rows

## Entry points

- `notebooks/SDP2_MLMA_Multiseed_Validation_CORRECTED.ipynb`
- `scripts/train_single_task.py`
- `scripts/20_multiseed_array.sh`
- `scripts/summarize_multiseed.py`

## Results

The complete aggregate tables are:

- `results/multiseed_summary/all_seed_scores.csv`
- `results/multiseed_summary/multiseed_summary.csv`

Task/model folders contain seed-specific metrics and row-level predictions for the additional server runs.

## Why seeds matter

Training includes random initialization, example order, dropout, and GPU operations. A seed fixes these choices for one run but does not prove that the result is stable.

The experiment changed at least one practical conclusion: seed 42 alone suggested a different directness winner than the three-seed mean. The final report therefore uses means and standard deviations rather than selecting the most favorable run.

## Stability warning

Some tasks show small standard deviations, while target group and target attribute are less stable for several encoders. Similar-looking mean values should not be described as decisive without paired statistics.
