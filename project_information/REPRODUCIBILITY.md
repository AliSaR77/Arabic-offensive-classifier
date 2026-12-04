# Reproducibility Guide

## Reproducibility levels

The repository distinguishes three levels of evidence:

1. **Directly reproducible from committed files:** final analysis notebooks, saved metrics, statistical tables, figures, website unit tests, and repository validation.
2. **Reproducible after obtaining public source data:** MLMA frozen splits and historical/modern training pipelines.
3. **Reproducible with team-authorized artifacts:** the unified seven-source corpus, the trained Experiment 5 checkpoint, and full contextual vector stores.

This distinction prevents a README from claiming one-click reproduction when data licenses, model size, or compute access make that untrue.

## Deterministic controls

- Frozen train/validation/test manifests.
- Main seed 42 and repeated seeds 43 and 44.
- Row identifiers retained in MLMA prediction files.
- Validation-based checkpoint selection.
- Paired original/fine-tuned contextual occurrences.
- Test rows kept untouched during fusion training.

GPU training may still show small platform-dependent variation.

## Full reproduction order

1. Acquire the source datasets listed in `data/README.md`.
2. Recreate the 71,585-row unified corpus using the documented schema and label mapping.
3. Run Experiment 2 to reproduce the five corpus studies.
4. Run Experiment 3 on the same frozen rows to isolate encoder freezing.
5. Save the Experiment 5 checkpoint locally.
6. Run Experiment 4 to generate paired contextual vectors and separation metrics.
7. Run Experiment 5 to build centroids, train the fusion layer, and evaluate the untouched examples.
8. Run Experiments 6–9 for the MLMA historical, modern, multi-task, and repeated-seed studies.
9. Run Experiment 10 to recreate final tables and figures.

## Large artifacts not committed

| Artifact | Reason | Expected local use |
| --- | --- | --- |
| Unified 71,585-row workbook | Mixed licenses, social-media text, and large size | Fine-tuning and contextual analysis |
| Experiment 5 `model.safetensors` | Larger than normal GitHub file limit | Website, inference, and embeddings |
| Full float16 contextual vector store | Multi-gigabyte generated artifact | Global token analysis |
| Hugging Face caches | Regenerable and machine-specific | Training and inference |

Do not use ordinary Git to store these files. Use approved private storage or a documented model/data release after license review.

## Validation

Run:

```bash
python scripts/validate_repository.py
```

Then run the website tests:

```bash
pytest application/website/tests -q
```

The deployable two-branch artifacts can be rebuilt from the reviewed Experiment
5 evidence by running:

```bash
python application/website/build_two_branch_artifacts.py
```

With the authorized local Experiment 5 checkpoint installed, reproduce the
protected 40-sentence evaluation using:

```bash
python application/website/evaluate_two_branch_test.py
```
