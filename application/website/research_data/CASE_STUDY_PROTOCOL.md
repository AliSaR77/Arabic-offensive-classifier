# Sentence-level indirect-offense review protocol

## Purpose

The review tests whether apparent OFF/NOT embedding separation reflects contextual
offensiveness or shortcuts such as source, topic, geography and dialect.

## Materials

- `word_trace_evidence.csv`: all selected word–sentence occurrences.
- `case_study_review.csv`: deterministic review sample balanced where possible by
  OFF/NOT gold label.
- `context_lexicon.csv`: final two-reviewer lexical record.
- `word_trace_summary.csv`: evidence counts by word and gold label.

## Independent review

Two team members independently complete these fields without seeing each other's
answers:

1. `human_context_interpretation`
2. `indirect_offense_failure` (`Yes`, `No`, or `Unclear`)
3. reviewer name
4. notes explaining the decision from the full sentence

They should also check the dataset source, gold label, directness label, model
prediction and probability. A word alone is never sufficient evidence.

## Adjudication

After independent review, compare decisions and record `review_agreement`. Resolve
disagreement in a short meeting and preserve both original judgments in the audit
log. Do not silently replace disputed annotations.

## Reporting

Report the number of examples reviewed, agreement rate, disagreement categories,
model errors, missed indirect offenses and representative examples. Do not claim
that PCA separation proves semantic understanding.
