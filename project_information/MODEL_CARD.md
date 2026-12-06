# Model Card

## Model

The main deployed binary model is MARBERTv2 fine-tuned for Arabic Offensive (OFF) versus Not Offensive (NOT) classification. The base checkpoint is `UBC-NLP/MARBERTv2`.

## Intended use

- Research on Arabic offensive-language detection.
- Human-reviewed prioritization of public content.
- Controlled evaluation of dialect and contextual errors.
- Educational demonstration through the local website.

## Out-of-scope use

- Automatic punishment, account reporting, or surveillance.
- Sole-source decisions about a person.
- Deployment in a new country, dialect, or platform without local evaluation.
- Treating the model probability as a legal or factual determination.

## Training data

The final unified experiment used 71,585 unique texts from seven Arabic sources: AraTox, Arabic YouTube comments, OSACT 2022, T-HSAB, L-HSAB, MPOLD, and Arabic MLMA. Source labels were mapped into OFF and NOT, and normalized duplicates were checked before splitting.

The complete corpus is not committed because the sources have different redistribution terms and contain social-media text. See `data/README.md`.

## Main configuration

| Parameter | Value |
| --- | --- |
| Base encoder | UBC-NLP/MARBERTv2 |
| Maximum sequence length | 128 |
| Maximum epochs | 5 |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Main seed | 42 |
| Selection metric | Validation Macro F1 |

## Performance

- Experiment 5A internal Macro F1: 0.9166.
- Controlled full-fine-tuning Macro F1: 0.9130.
- Frozen-encoder Macro F1 on the same rows: 0.7811.
- Experiment 1 fully external MLMA Macro F1: 0.7150.
- Deployed website checkpoint (separate run) on the same 7,159 internal test rows: accuracy 0.9214, Macro F1 0.9205.
- Experiment 5A, the deployed checkpoint, and the controlled rerun are three distinct runs and must not be averaged.

The internal and external scores measure different data populations and must not be compared as though they were one leaderboard.

## Known limitations

- Performance falls under source and annotation shift.
- Identity, political, geographic, or topic words may become shortcuts.
- Indirect offense remains difficult.
- The context branch was quantitatively tested for only five selected words.
- The 40-example final two-branch test is untouched by fusion training but manually constructed.
- Dialect and demographic fairness require broader evaluation.

## Safeguards

- Display both class probabilities and limitations.
- Require human confirmation for consequential action.
- Keep local inference available.
- Preserve source-aware and external evaluation.
- Do not expose credentials or restricted raw data in Git.
