# Final-System Rubric Evidence

This document maps the submitted system directly to the supervisor and
examiner final-system rubric. It separates measured evidence from limitations;
the repository does not claim that private model weights or restricted data can
be reproduced from public Git alone.

## Build quality — 20%

| Rubric criterion | Implemented evidence | Verification |
| --- | --- | --- |
| Reliable and consistent operation | The sentence classifier, batch service, conditional context branch, word tracing, and evidence views are isolated services. Missing private weights produce an explicit unavailable state instead of a fabricated prediction. | `python scripts/verify_final_system.py`; `application/website/tests/` |
| Presentation and ease of use | Arabic RTL input, seven focused tabs, example buttons, compact batch preview, downloadable results, probabilities, model status, Guide, and Model & Results views. | `application/website/app.py`; report Figures 11–15 |
| Safe operation | Local inference, validated input length and file size, row limits, formula-safe spreadsheet export, restricted-model separation, secret scanning, responsible-use warnings, and human-review requirement. | `project_information/SECURITY.md`; `project_information/ETHICS_AND_RESPONSIBLE_USE.md`; regression tests |
| Environmental and sustainability aspects | CPU deployment requires no GPU; context processing runs only for five supported words; inference is capped at 128 tokens; model and vector artifacts are reused instead of retrained for every demonstration. | CPU benchmark JSON; final report Sections 7.4.3–7.4.4 |
| Professional release quality | Ten numbered experiment folders, per-experiment READMEs, model card, citation metadata, license, data inventory, release inventory, integrity manifest, CI, and documented private-artifact boundary. | `python scripts/validate_repository.py` |

## Performance — 80%

### Functional correctness and reliability

The public regression suite reports **34 passed and 2 skipped**. The skips are
the real-model integration tests that require the private 623.79 MiB checkpoint;
they are opt-in rather than silently mocked. Covered behavior includes:

- preprocessing parity and version checks;
- valid probabilities and OFF/NOT label mapping;
- CPU fallback and single model loading;
- CSV/XLSX validation, row preservation, limits, and safe export;
- Gradio construction and real HTTP startup;
- supported-word contextual fusion and explicit no-word fallback;
- word-trace evidence retrieval and export.

The protected 40-sentence proof-of-concept evaluation reproduces 33/40 correct
for the sentence branch, 35/40 for context, and 37/40 for the combined model.
Because the set later informed design retention and covers only five words, it
is reported as feasibility evidence, not universal improvement.

### Measured speed and resource use

Evidence file: `docs/final_report/evidence/inference_benchmark.json`.

| Measure | Observed result |
| --- | ---: |
| Platform | Windows 11, 8-core/16-thread AMD CPU, 13.86 GiB RAM |
| Cold model load | 10.12 s |
| Mean single-sentence latency | 59.74 ms |
| p95 single-sentence latency | 80.24 ms |
| Single-sentence throughput | 16.74 sentences/s |
| Batch-8 throughput | 66.95 sentences/s |
| Peak process RAM | 989.05 MiB |
| Model files on disk | 623.79 MiB |

These values exclude browser rendering and network latency. They demonstrate a
local CPU prototype, not production-scale service capacity.

### Adaptability and maintainability

- CPU/CUDA selection and model location are configuration driven.
- Single-text, batch, research evidence, and two-branch logic are separated.
- Unsupported vocabulary falls back to the general sentence classifier.
- Public MLMA experiments can be rebuilt after acquiring their source data.
- The private corpus, checkpoint, and large contextual vectors have explicit
  acquisition and expected-path documentation.
- CI verifies every public commit without requiring restricted artifacts.

## Reproduce the public final-system checks

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r application/website/requirements.txt
python scripts/verify_final_system.py
```

Expected result: repository validation passes, Python compilation succeeds,
and pytest reports `34 passed, 2 skipped`.

## Evidence boundary

The final model weights and unified corpus are excluded because of file size,
licensing, and social-media privacy considerations. The local demonstration
requires the authorized checkpoint described in `application/website/README.md`.
The public repository remains sufficient to audit the architecture, tests,
metrics, row-level MLMA results, figures, and responsible-use controls.
