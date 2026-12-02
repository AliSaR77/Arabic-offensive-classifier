# Context-tracing research data

`word_trace_evidence.csv` is generated from the frozen project workbook with:

```bash
python prepare_word_trace_data.py path/to/SDP2_All_Datasets_Clean_Corpus_v2_FIXED.xlsx
```

The generator copies sentence text, provenance, gold OFF/NOT labels and MLMA
directness labels where available. It deliberately leaves predictions,
probabilities, PCA coordinates and human interpretations empty rather than
fabricating them.

When the local fine-tuned model bundle is installed, the website calculates any
missing predictions and probabilities for displayed rows. These runtime values
can be exported from the interface.

For paired contextual plots, merge the embedding notebook's occurrence-level
export into the evidence file by `evidence_id` or by the documented stable source
identifier. Supported coordinate columns are `original_pca_x`, `original_pca_y`,
`finetuned_pca_x`, `finetuned_pca_y`, and `token_occurrence_index`.

Do not compare PCA coordinates produced by separate independent PCA fits. Hover
text must refer to the same corpus occurrence.

`context_lexicon.csv` is a review template, not a completed linguistic resource.
Two team members must review every retained interpretation and record agreement.
