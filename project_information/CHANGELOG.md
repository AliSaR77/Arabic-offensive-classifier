# Changelog

## Final-system release — 2026-12-06

- Verified the authentic private checkpoint against saved Experiment 5 outputs
  and added a repeatable private-model preflight.
- Added 1,000-row sustained-operation and repeated-inference regression tests.
- Added local diagnostic logging while retaining safe user-facing errors.
- Replaced the repository report with the exact 78-page submitted PDF and its
  matching editable Word source.
- Added automated final-system verification and release-integrity checks.
- Added one-command final-system verification covering repository safety,
  Python compilation, and website regression tests.
- Expanded GitHub Actions from a structure-only check to the complete public
  regression suite: 36 passed tests and 2 private-artifact integration skips.
- Recorded measured CPU latency, throughput, model size, and peak memory beside
  the application validation evidence.
- Removed the obsolete combined-annex PDF from the active release.

## Repository information cleanup — 2026-12-04

- Moved supporting model, reproducibility, validation, ethics, security, release, and integrity documents from the repository root into `project_information/`.
- Added a plain-language index for those documents.
- Updated root and experiment links plus repository validation requirements.
- Kept the main README, contributor record, citation metadata, license, environment files, and installation requirements at the root.

## Final typography and pagination audit — 2026-12-04

- Removed the internal feedback/rubric traceability table from the submitted
  report.
- Standardized all visible report text to Times New Roman with consistent body,
  heading, caption, equation, contents-list, and table sizes.
- Rebuilt the contents, list of figures, and list of tables from the actual
  rendered headings and captions; corrected the verification/validation titles.
- Prevented table rows from splitting, repeated table headers, and moved the
  validation scenarios to a clean page.
- Removed the accidental nearly empty contents page and consolidated the
  abbreviations and acknowledgements without leaving a blank page.
- Completed a 44-page rendered inspection with 19 sequential figures, 32
  sequential tables, no blank pages, and no remaining Table 33.

## Final rubric-complete report package — 2026-12-03

- Replaced the final report with the fully audited 48-page revision and added a
  single submission PDF containing the complete original SDP1 specification and
  interim SDP2 progress report as annexes.
- Added lists of figures, tables, and abbreviations; corrected verification and
  validation terminology; standardized 19 figure and 33 table captions.
- Added measured CPU latency, throughput, RAM, model-size evidence, and
  per-source frozen-test error analysis with reproducible scripts.
- Added the weighted engineering design-selection matrix, numerical two-branch
  fusion example, complete MLMA seed-level results, supervisor meeting minutes,
  cost justification, project constraints, standards, sustainability, impacts,
  risks, and a feedback-to-evidence traceability matrix.
- Preserved the evidence limits: one manual reviewer, no valid inter-annotator
  agreement estimate, and a five-word 40-sentence two-branch proof of concept.

## Final research release — 2026-12-02

- Reorganized the project into two connected research tracks and 10 numbered
  experiment folders.
- Added a README to every experiment with purpose, inputs, entry points,
  outputs, findings, and limitations.
- Consolidated final reports, presentation files, figures, animations, frozen
  splits, and row-level results.
- Added reproducibility, model-card, ethical-use, citation, contributor,
  security, and data-availability documentation.
- Removed personal paths, caches, credentials, raw restricted data, and model
  weights that are unsuitable for ordinary Git history.
- Added automated repository validation for GitHub Actions.
- Added the isolated two-branch website module with five contextual word
  centroids, frozen fusion inference, explicit Branch 1 fallback, and the
  protected 40-sentence evaluation outputs.
- Added separate Word Trace and Research Evidence tabs, improved light-table
  readability, and simplified batch results with automatic sentence-column
  selection.
