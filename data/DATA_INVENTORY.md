# Release Data Inventory

This public-release repository does not contain the full 71,585-row corpus or
the internal 635 MB workbook. The raw sources have different redistribution
terms and include social-media text, so they must be obtained from their
official releases and stored locally under the ignored `data/raw/` directory.

The repository includes the material needed to audit the reported experiments:

- `manifests/dataset_catalog.csv`: source-level row counts and provenance.
- Experiment 5: manually reviewed hidden-meaning evidence and an untouched
  40-sentence proof-of-concept test set.
- Experiment 6: frozen MLMA split files.
- Experiments 6–10: row-level predictions, summaries, run metadata, logs, and
  analysis notebooks where redistribution permits.

All paths in notebooks are intended to be changed in a single setup cell. No
file in this release depends on a contributor's personal computer path.
