# Experiment 01: Corpus and Preprocessing

## Question

Can seven heterogeneous Arabic offensive-language sources be converted into one traceable binary corpus without duplicate leakage?

## Sources

The final corpus contains 71,585 unique texts: 38,830 OFF and 32,755 NOT.

| Dataset | Total | Main coverage |
| --- | ---: | --- |
| AraTox | 32,915 | Six broad Arabic varieties and MSA |
| Arabic YouTube comments | 11,077 | Multi-dialect video comments |
| OSACT 2022 | 8,556 | Twitter/X, dialectal Arabic and MSA |
| T-HSAB | 5,951 | Tunisian Arabic |
| L-HSAB | 5,741 | Lebanese and Syrian Arabic |
| MPOLD | 3,999 | Twitter/X, Facebook, and YouTube |
| MLMA Arabic | 3,346 | Twitter/X with multi-aspect labels |

## Procedure

1. Inspect each source schema, license, original labels, and identifiers.
2. Retain the original text and source provenance.
3. Map source labels to binary OFF/NOT for the binary track.
4. Normalize a separate copy of the text for duplicate detection.
5. Detect duplicates within and across sources before splitting.
6. Flag conflicting labels rather than silently choosing one.
7. Freeze experiment-specific train, validation, and test populations.

## Files

- `results/corpus_composition.png`: final source and label composition.
- `results/MLMA_LABEL_AUDIT.md`: MLMA label audit.
- `results/mlma_audits/`: source and frozen-split audits used by the MLMA track.
- `../../data/manifests/dataset_catalog.csv`: complete source catalog.

The unified private workbook is not committed. See `../../data/README.md`.

## Verification

- Final source totals reconcile to 71,585.
- Duplicate checks occur before splitting.
- Source provenance is preserved.
- MLMA task labels remain separate in the MLMA experiments.

## Limitation

The seven datasets use different annotation policies and are not a statistically representative sample of every Arabic-speaking country or platform.
