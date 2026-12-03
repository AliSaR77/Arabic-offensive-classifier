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

The per-source rerun uses the saved deployment checkpoint and the seed-42
80/10/10 split. Its aggregate Macro F1 is 0.9130, so it is reported separately
from the original Experiment 5A Macro F1 of 0.9166. The two values come from
different saved checkpoints and must not be merged.
