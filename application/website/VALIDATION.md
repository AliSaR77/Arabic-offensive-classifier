# Validation

Final verification date: 2026-12-06

## Approved website module

- The original Experiment 5 single-sentence classifier remains isolated from
  the two-branch proof of concept.
- Branch 2 supports only `كلب`, `خنزير`, `عبد`, `منحرف`, and `وسخ`. If no
  supported word is present, the interface explicitly skips Branch 2 and uses
  the Branch 1 result without fusion.
- The compact deployable artifacts contain two contextual centroids per word
  and the frozen two-feature logistic fusion parameters. Model weights are not
  committed.
- The committed Word Trace evidence contains 1,001 word–sentence occurrences
  across eight reviewed words, with exact-word search, result limiting, PCA
  display when coordinates exist, and UTF-8 export.
- Batch upload now prefers a column named `sentence` and presents a compact
  preview while preserving the complete downloadable results.

## Automated and runtime validation

- Public regression suite: **36 passed, 2 skipped**.
- Private real-checkpoint integration suite: **2 passed**.
- Repository validation passed for all 10 documented experiment folders.
- Actual local Experiment 5 MARBERTv2 model and tokenizer loading succeeded on
  CPU, and the Gradio application returned HTTP status 200.
- The protected 40-sentence evaluation exactly reproduced the saved results:

| Method | Accuracy | OFF precision | OFF recall | OFF F1 | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sentence branch | 0.825 | 0.7407 | 1.0000 | 0.8511 | 7 |
| Context branch | 0.875 | 0.8947 | 0.8500 | 0.8718 | 5 |
| Combined model | **0.925** | **0.8696** | **1.0000** | **0.9302** | **3** |

- The exact preprocessing was recovered from `SDP2_01_Data_Preparation.ipynb`
  and checked against representative placeholders, whitespace, diacritics,
  Tatweel, and Alef variants.
- CSV/XLSX validation, row ordering, invalid rows, limits, result-column
  collisions, formula-safe exports, automatic sentence-column selection, and
  compact previews are covered by tests.

The two opt-in integration tests remain skipped in ordinary CI because they
require the private checkpoint and notebook reference files. Gradio 5.x emits
known deprecation warnings for APIs scheduled to change in version 6.

## Measured CPU deployment performance

The saved benchmark in `docs/final_report/evidence/inference_benchmark.json`
was collected after three warm-up requests on an 8-core/16-thread AMD CPU with
13.86 GiB RAM. It excludes browser rendering and network delay.

| Measure | Result |
| --- | ---: |
| Cold model load | 10.12 s |
| Mean single-sentence latency | 59.74 ms |
| p95 single-sentence latency | 80.24 ms |
| Single-sentence throughput | 16.74 sentences/s |
| Batch-8 throughput | 66.95 sentences/s |
| Peak process RAM | 989.05 MiB |
| Model files on disk | 623.79 MiB |

## Sustained private-model preflight

The final private checkpoint passed checksum verification and exact saved-output
parity. A 1,000-row CPU batch completed in 18.31 seconds (54.62 rows/s) with
zero failed rows and preserved order. The same preflight verified cached model
loading, contextual activation for a supported word, and unchanged Branch 1
fallback when no supported word was present. The machine-specific output is in
`review_outputs/demo_preflight_report.json`.

This is a five-word proof of concept based on 60 reviewed development examples
and a constructed 40-sentence test set. It is not evidence of universal
improvement across unseen words, sources, or dialects.
