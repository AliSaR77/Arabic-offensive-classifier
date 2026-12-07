# Release Inventory

This repository is the cleaned, GitHub-ready handoff of the SDP2 project. It
contains 10 documented experiment folders, the research application, final
report, presentation material, figures, result tables, frozen MLMA splits,
row-level predictions, and repository validation tools.

The authoritative submitted report is the 78-page
`docs/final_report/COSC06-SDPII Final Report.pdf`. The repository also includes
automated final-system verification so that build
quality and performance claims can be verified directly.

## Included

- 10 experiment READMEs and their available notebooks, scripts, figures, and
  result tables.
- Frozen MLMA split files and row-level results for auditable comparisons.
- Contextual-embedding metrics and selected context tables.
- Reviewed hidden-meaning evidence, fusion outputs, and the protected
  40-sentence proof-of-concept test set.
- Website source, configuration example, compact two-branch centroids and
  fusion parameters, word-tracing research data, evaluation outputs, and tests.
- Submitted final report in DOCX and PDF; presentation in PPTX and PDF; two MP4
  architecture animations.
- A continuous-integration check for structure, notebook validity, oversized
  files, personal paths, common credential patterns, Python compilation, and
  the 34-test website regression suite.
- The complete 71,585-row cleaned corpus workbook.
- The final Experiment 5 checkpoint, with `model.safetensors` managed by Git LFS.

## Intentionally excluded

- Temporary raw-source downloads that are already represented in the released cleaned corpus.
- Other intermediate checkpoints and multi-gigabyte contextual vector stores.
- User uploads, caches, temporary outputs, secrets, and API credentials.
- Personal absolute paths and contributor machine-specific configuration.

## Why the exclusions matter

Temporary downloads, caches, and intermediate checkpoints are machine-specific
or regenerable. The released cleaned corpus and final checkpoint are the exact
artifacts needed to run and audit the submitted system.
