# Release record

| Item | Value |
| --- | --- |
| Release tag | `v1.0-final` (the commit that contains this file) |
| Baseline commit before the final polish | `0394a80` |
| Earlier evidence commits cited in the report | `f614479` (results frozen), `314cbb9` (CPU benchmark and per-source evidence) |
| Submitted report | `docs/final_report/COSC06-SDPII Final Report.pdf` (78 pages) |
| Submitted report SHA-256 | `01DEB5D1704A2ADB1E6177D894E4715108B08DADC9FE98E16C1E59C4598FBA3A` |
| Model weights (`model.safetensors`) SHA-256 | `E39E6368957AA3F7471110192AAFC667C1BC2AA9F6F6934E419C1ED37909DC24` |
| Model weights size | 621.22 MiB (stored through Git LFS) |
| Released corpus | `data/release/SDP2_All_Datasets_Clean_Corpus_v2_FIXED.xlsx` (71,585 rows) |
| Release integrity manifest | `project_information/MANIFEST.sha256` (`python scripts/release_manifest.py --check`) |

## What the final polish changed

- `application/website/training_preprocessing.py` was listed in `.gitignore` and
  therefore missing from GitHub, so a fresh clone could not load the model.
  The file is now tracked and covered by a test.
- Added `docs/RUN_THE_WEBSITE.md` with exact run steps for Windows and Linux.
- Added `scripts/download_model.py`, which downloads or copies the authorized
  model bundle and verifies its checksum before use.
- Added `requirements.lock` with the exact top-level versions used by the final
  Windows/Python 3.12.16 audit: 36 public website tests, 8 release tests, and 2
  private-checkpoint integration tests passed.

No experiment code, saved result, figure or report text was changed.

## How to verify a download

```powershell
Get-FileHash -Algorithm SHA256 application\website\models\marbertv2_experiment5\model.safetensors
```

The output must equal the model checksum above. If a clone contains only an LFS
pointer, run `git lfs install` followed by `git lfs pull`.
