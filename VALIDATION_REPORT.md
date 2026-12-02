# Validation Report

Validation date: 2026-12-02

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
| Final package size after model-weight exclusion | Approximately 78 MB |

The website includes a pytest suite under `application/website/tests/`.
Running it requires the dependencies in `application/website/requirements.txt`.
The real-model integration tests are intentionally opt-in because model weights
are not distributed in Git.

## Re-run

```bash
python scripts/validate_repository.py
python -m compileall -q scripts application/website experiments
pip install -r application/website/requirements.txt
pytest -q application/website/tests
```
