# Data

## What is included

- A dataset catalog with the seven sources, final row counts, platforms, dialect coverage, and intended role.
- Data inventories and audit summaries.
- Frozen MLMA splits inside Experiment 6.
- Row-level MLMA predictions required for verification.
- Manually constructed untouched two-branch examples and reviewed research evidence inside Experiment 5.

## What is not included

The complete 71,585-row unified corpus is not committed. It combines datasets with different redistribution terms and contains social-media text. The 635 MB internal workbook is also unsuitable for ordinary GitHub history.

Researchers should obtain each source from its official release, confirm its license, and place it under a local ignored directory such as:

```text
data/
  raw/
    aratox/
    youtube_comments/
    osact2022/
    t_hsab/
    l_hsab/
    mpold/
    mlma/
```

`data/raw/` is ignored by Git.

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
- Do not publish restricted raw text without license review.
- Keep source identifiers only where required for reproducibility.
