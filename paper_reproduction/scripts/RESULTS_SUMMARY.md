# SDP2 comparative evaluation status

## Locked protocol

- Training corpus: 20,820 unique examples.
- Train/validation/internal test: 16,656 / 2,082 / 2,082, stratified with seed 42.
- External MLMA: 3,346 examples; exact normalized-text overlap with training: 0.
- Shared comparison set: 900 examples; 300 Direct Offensive, 300 Indirect Offensive, 300 Not Offensive.
- Primary metric: Macro F1.

## Completed results on the same shared 900 examples

| Model | Accuracy | Macro F1 | OFF F1 | Direct FNR | Indirect FNR | Indirect - Direct FNR |
|---|---:|---:|---:|---:|---:|---:|
| MARBERTv2 Experiment 1 | 76.22% | 74.06% | 81.55% | 14.00% | 28.33% | +14.33 pp |
| Character TF-IDF + Linear SVM | 70.67% | 69.50% | 75.46% | 27.67% | 37.00% | +9.33 pp |
| Character TF-IDF + Logistic Regression | 68.89% | 68.09% | 73.13% | 28.67% | 44.33% | +15.67 pp |
| Arabic-to-English OPUS-MT + English Twitter-RoBERTa | 40.33% | 35.30% | 53.34% | 57.00% | 40.67% | -16.33 pp |

## Full MLMA results

| Model | Rows | Accuracy | Macro F1 | Errors |
|---|---:|---:|---:|---:|
| MARBERTv2 Experiment 1 | 3,346 | 75.34% | 71.50% | 825 |
| Character TF-IDF + Linear SVM | 3,346 | 67.63% | 65.07% | 1,083 |
| Character TF-IDF + Logistic Regression | 3,346 | 65.90% | 63.97% | 1,141 |

## Current interpretation

MARBERTv2 is the strongest completed approach, but its external Macro F1 remains far below its internal result. Indirect offense remains harder for MARBERT and both traditional models. The tested translation pipeline is substantially weaker and has a different error pattern; it cannot be treated as a competitive replacement in its current form.

Rows involving women and gender targets are a major MARBERT error concentration, but subgroup conclusions must always be reported with their sample sizes. Very small identity groups cannot support stable claims.

## Incomplete external-provider results

The ChatGPT and Claude runners are implemented and safety-tested, but no API requests have been made because provider credentials and a paid-use budget are not available. Do not insert placeholder LLM scores into a report.
