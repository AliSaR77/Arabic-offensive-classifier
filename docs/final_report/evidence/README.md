# Final report engineering evidence

This folder contains the compact, machine-readable evidence added during the
final rubric audit. It does not replace the row-level experiment outputs in the
numbered experiment folders.

| File | Purpose |
| --- | --- |
| `inference_benchmark.json` | Measured CPU model-loading time, single-request latency, batch throughput, RAM use, and model size. |
| `per_source_internal_test_results.csv` | Frozen internal-test performance and error rates for each of the seven corpus sources. |
| `per_source_internal_test_metadata.json` | Checkpoint, split, seed, and evaluation notes needed to interpret the per-source table. |

The accompanying reproduction utilities are:

- `scripts/benchmark_inference.py`
- `scripts/per_source_internal_evaluation.py`

The per-source rerun uses the saved website deployment/benchmark checkpoint and
the seed-42 source-stratified 80/10/10 split. Across 7,159 rows it made 563
errors (92.14% accuracy). This is a separate checkpoint and evaluation from the
controlled full-versus-frozen rerun (Macro F1 0.9130). Its 334-row MLMA subset
is also different from the held-out MLMA population used in that controlled
rerun, so the two MLMA Macro F1 values must not be treated as duplicates or
expected to match.

| `binary_tfidf_baseline.json` | Measured TF-IDF plus logistic-regression baseline on the same 57,268 / 7,158 / 7,159 seed-42 split (Macro F1 0.8948; MLMA subset 0.6578). Reproduce with `scripts/binary_tfidf_baseline.py <workbook.xlsx> <output.json>`. |

Note on earlier numbers: `docs/PROJECT_LOG.md` and some earlier files record 0.9143 Macro F1 and 91.52% accuracy for the website checkpoint. The final report uses the values recomputed from `per_source_internal_test_results.csv` (accuracy 0.9214, Macro F1 0.9205 on the 7,159 seed-42 internal test rows); the earlier values are superseded.
