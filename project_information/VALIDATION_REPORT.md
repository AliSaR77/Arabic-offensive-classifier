# Validation Report

Validation date: 2026-12-06

## Completed checks

| Check | Result |
| --- | --- |
| Ten numbered experiment folders present | Pass |
| README present in every experiment | Pass |
| Required project, data, model, ethics, and citation files present | Pass |
| All included notebooks parse as valid JSON and contain cells | Pass |
| No file exceeds the repository's 95 MB safety threshold | Pass |
| No personal Windows user paths detected in published text files | Pass |
| No common API-key, token, or private-key patterns detected | Pass |
| Python scripts compile without syntax errors | Pass |
| Website regression suite | Pass: 36 passed, 2 intentionally skipped |
| Private real-model integration | Pass: 2 passed |
| Sustained 1,000-row CPU batch | Pass: 0 failures; row order preserved |
| Gradio HTTP startup smoke test | Pass |
| CPU latency, throughput, memory, and model-size benchmark retained | Pass |
| Final package size after model-weight exclusion | Approximately 78 MB |

The real-model integration tests are intentionally opt-in because model weights
are not distributed in Git. The ordinary suite still tests application startup,
single and batch callbacks, preprocessing, input validation, formula-safe
exports, context/fusion behavior, word-trace evidence, and explicit Branch 1
fallback.

## Re-run

```bash
python scripts/verify_final_system.py
```
