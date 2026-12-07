# Data

## What is included

- A dataset catalog with the seven sources, final row counts, platforms, dialect coverage, and intended role.
- Data inventories and audit summaries.
- Frozen MLMA splits inside Experiment 6.
- Row-level MLMA predictions required for verification.
- Manually constructed untouched two-branch examples and reviewed research evidence inside Experiment 5.
- The complete cleaned 71,585-row corpus and audit workbook at `release/SDP2_All_Datasets_Clean_Corpus_v2_FIXED.xlsx`.

## Released corpus

The project team confirms redistribution permission for the released workbook,
including its social-media text and source identifiers. The workbook contains
68,239 internal rows and 3,346 MLMA external-test rows, for 71,585 rows in
total. `data/raw/` remains ignored so that temporary source downloads and API
exports are not committed accidentally.

## Unified schema

The fine-tuning notebooks expect equivalent fields for:

| Field | Meaning |
| --- | --- |
| `text` or `sentence` | Original Arabic text after source loading |
| `label` or `gold_label` | Binary `OFF` or `NOT` |
| `source` | Dataset provenance |
| `source_id` | Source-specific row identifier |
| `normalized_text` | Duplicate-check representation |

Exact input column names differ by notebook and are printed before training. Update only the data-path cell when using the original project workbook.

## Label mapping

- Normal or non-offensive labels map to `NOT`.
- Offensive, abusive, hate, vulgar, or active AraTox toxicity categories map to `OFF` for the binary track.
- MLMA reconstruction retains the five original task definitions rather than forcing them into the binary mapping.

## Data safety

- Do not commit API keys or platform credentials.
- Do not reintroduce usernames removed by the source datasets.
- Reuse the released text only within the permissions and attribution requirements of its original sources.
- Keep source identifiers only where required for reproducibility.
