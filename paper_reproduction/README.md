# Paper reproduction

This directory contains the materials used to reproduce and audit the relevant experiments from the source paper. It connects the fine-tuning workflow to the paper’s data definitions, task descriptions, evaluation procedures, and reported results.

## Files

- `notebooks/SDP2_MLMA_Five_Experiments.ipynb` — reproducible five-task fine-tuning workflow.
- `source/paper.txt` — source paper text used to define the reproduction scope.
- `results/MLMA_PAPER_EXPERIMENT_PROTOCOL.md` — experiment boundaries and reproduction protocol.
- `results/MLMA_LABEL_AUDIT.md` — audit of released labels and differences between the paper and available data.

## Data and evaluation

The clean project corpus is included in `../data/supervisor_evaluation/` because this is a private evaluation repository. Dataset provenance and access conditions must be reviewed before public release.

## Reproduction

Run the notebook using the documented dataset version, preprocessing rules, split manifest, random seed, model configuration, and metric definitions. Compare results only when task populations and labels are compatible.

## Discrepancies

Any difference from the paper must identify its cause, such as a changed release, unavailable source file, preprocessing mismatch, split difference, or metric definition. Results must not be silently modified to force agreement.
