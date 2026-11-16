# MLMA Arabic Label Audit

## Objective

Verify how the released MLMA Arabic annotations were converted into the binary `NOT`/`OFF` task and the `Direct Offensive`/`Indirect Offensive` subgroups before reproducing the paper's experiments.

## Sources checked

- Official MLMA Arabic release (`ar_dataset.csv`) from the authors' GitHub repository.
- The matching Hugging Face copy of the release.
- Paper: *A Multilingual and Multi-Aspect Hate Speech Analysis Dataset* (Ousidhoum et al., 2019), especially Table 2.
- Project workbook: `SDP2_Final_Preprocessed_Datasets.xlsx`, sheet `MLMA_Arabic`.
- Project preparation notebook: `SDP2_01_Data_Preparation.ipynb`.

The GitHub and Hugging Face releases contain the same 3,353 records and label values.

## Binary-label rule

The released dataset permits multiple sentiment labels. The authors' repository defines the binary task as follows:

- `NOT`: the sentiment annotation is exactly the single label `normal`.
- `OFF`: every other sentiment annotation, including combinations containing `normal` together with an offensive label.

For `OFF` examples, the released `directness` field supplies the direct/indirect subgroup.

This rule is consistent with the project's current harmonization:

- `Not Offensive` -> `NOT`
- `Direct Offensive` -> `OFF`
- `Indirect Offensive` -> `OFF`

## Results

| Source | Total rows | NOT | Direct OFF | Indirect OFF | OFF total |
|---|---:|---:|---:|---:|---:|
| Paper Table 2 (published) | 3,353 | 915 implied | 1,684 | 754 | 2,438 |
| Official released CSV | 3,353 | 915 | 1,171 | 1,267 | 2,438 |
| Project cleaned workbook | 3,346 | 914 | 1,169 | 1,263 | 2,432 |

The paper and released data agree on the total number of offensive examples (`2,438`) but disagree on how those examples are divided into direct and indirect classes. The difference is large and cannot be explained by the project's removal of seven rows.

The paper's hostility-label count for `normal` is not the binary `NOT` count because `normal` can occur within a multilabel annotation. The binary `NOT` count of 915 is obtained from records whose sentiment is exactly `normal`; it is also implied by `3,353 - 2,438`.

## Effect of project cleaning

The current project workbook has seven fewer records than the official release. They were removed by normalized-text duplicate/conflict handling:

- Five records were redundant members of duplicate groups whose retained examples preserve the same binary label.
- Two records formed a normalized-text conflict: one was exactly `normal` and the other was offensive. Both were removed.
- One agreeing binary-label duplicate also had a directness disagreement: indirect record `959` was removed and direct record `1213` was retained.

Full row-level provenance is stored in `mlma_removed_rows.csv`.

## Audit conclusion

1. The project's binary mapping is correct according to the released MLMA documentation.
2. The cleaned 3,346-row project copy is suitable for the project's harmonized corpus, provided its duplicate-removal policy is reported.
3. It must not be presented as an exact reproduction of the paper's original 3,353-row dataset.
4. The direct/indirect counts printed in Table 2 cannot be reconstructed from the currently released GitHub/Hugging Face annotations.
5. We must report both the published counts and the released-data counts instead of changing labels to force agreement.

## Reproduction decision

For the paper-reproduction track, begin with the official 3,353-row release and preserve the authors' labels. Report the Table 2 discrepancy explicitly. For new controlled experiments, use a frozen, duplicate-group-aware split so normalized duplicates cannot cross training and evaluation boundaries.

