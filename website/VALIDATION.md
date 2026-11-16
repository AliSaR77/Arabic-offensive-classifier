# Validation

Validated on Python 3.12 with Gradio 5.50.0 in the supplied environment.

- `python -m pytest -q --disable-warnings`: **27 passed, 2 skipped**.
- Actual Gradio HTTP startup test returned status 200 and checked both analysis buttons are disabled without model/preprocessing.
- Arabic UI configuration, result escaping, test-only callbacks, input rejection, unavailable service rejection, probability checks, strict saved label mapping, offline loader flags, evaluation-mode call, one-time loading and CPU selection are covered.
- CSV/XLSX reads, row ordering, invalid rows, row limits, output-column collision rejection and spreadsheet-formula export protection are covered.
- Python modules compile successfully.
- The exact preprocessing was recovered from `SDP2_01_Data_Preparation.ipynb` cells 17 and 21, installed as `training_preprocessing.py`, and checked directly against representative placeholder, whitespace, diacritic, Tatweel, and Alef-variant cases.
- Two opt-in real-model tests remain pending until the actual local model files and notebook reference outputs are available together.

Not validated here: real model or tokenizer loading, real CPU/GPU inference, notebook parity, real model quality, browser-rendered appearance, native browser Arabic controls, or live batch download through a browser. Browser binaries could not be downloaded in this restricted environment. Gradio deprecation warnings are expected for the pinned 5.x interface APIs; the package deliberately does not target Gradio 6.

Mocks are confined to tests and do not produce production predictions. The original model weights are not packaged; the verified preprocessing is packaged and versioned. See README.md for the remaining integration checklist and commands.
