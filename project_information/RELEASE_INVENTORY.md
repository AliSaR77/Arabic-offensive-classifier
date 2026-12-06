# Release Inventory

This repository is the cleaned, GitHub-ready handoff of the SDP2 project. It
contains 10 documented experiment folders, the research application, final
report, presentation material, figures, result tables, frozen MLMA splits,
row-level predictions, and repository validation tools.

The authoritative submitted report is the 78-page
`docs/final_report/COSC06-SDPII Final Report.pdf`. The repository also includes
a final-system rubric evidence map and a live-demo checklist so that build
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

## Intentionally excluded

- The 71,585-row private unified workbook and raw source downloads.
- The 651 MB MARBERTv2 checkpoint and other model weights.
- User uploads, caches, temporary outputs, secrets, and API credentials.
- Personal absolute paths and contributor machine-specific configuration.

## Why the exclusions matter

Raw datasets retain their original licenses and may contain social-media text.
The trained checkpoint exceeds GitHub's ordinary per-file limit. Excluding
these items keeps the public repository safer and portable while preserving
the metadata, evaluation outputs, and instructions needed to audit the work.
