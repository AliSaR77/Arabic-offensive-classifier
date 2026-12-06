"""Build the sentence-level evidence table used by the research interface.

This script never invents predictions or explanations.  It copies gold labels and
provenance from the frozen project workbook. Prediction and PCA
columns remain empty until they are produced by the corresponding model run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_WORDS = [
    "خنازير",
    "منحرف",
    "تحرش",
    "عورة",
    "الشيعة",
    "السنة",
    "يهود",
    "الكويت",
    "مدينة",
    "بحر",
]


def _read_sources(workbook: Path) -> pd.DataFrame:
    internal = pd.read_excel(
        workbook,
        sheet_name="Training_Master",
        usecols=["source", "source_id", "tweet_model", "original_label", "binary"],
    )
    internal["directness_label"] = ""
    internal["evaluation_population"] = "harmonized_corpus"

    external = pd.read_excel(
        workbook,
        sheet_name="MLMA_External_Test",
        usecols=[
            "source",
            "source_id",
            "tweet_model",
            "original_label",
            "binary",
            "offense_type",
        ],
    ).rename(columns={"offense_type": "directness_label"})
    external["evaluation_population"] = "external_mlma"
    return pd.concat([internal, external], ignore_index=True)


def build_evidence(workbook: Path, words: list[str]) -> pd.DataFrame:
    corpus = _read_sources(workbook)
    corpus["tweet_model"] = corpus["tweet_model"].fillna("").astype(str)
    rows: list[pd.DataFrame] = []
    for word in words:
        matches = corpus[corpus["tweet_model"].str.contains(word, regex=False)].copy()
        if matches.empty:
            continue
        matches.insert(0, "search_word", word)
        rows.append(matches)
    if not rows:
        raise ValueError("None of the selected words occur in the supplied workbook.")

    evidence = pd.concat(rows, ignore_index=True)
    evidence = evidence.rename(columns={"tweet_model": "sentence", "binary": "gold_label"})
    evidence.insert(0, "evidence_id", [f"TRACE-{i:06d}" for i in range(1, len(evidence) + 1)])

    # These fields are deliberately blank.  They are populated only from real
    # model inference or the contextual-embedding notebook export.
    for name in [
        "model_prediction",
        "off_probability",
        "not_probability",
        "prediction_correct",
        "original_pca_x",
        "original_pca_y",
        "finetuned_pca_x",
        "finetuned_pca_y",
        "token_occurrence_index",
        "human_context_interpretation",
        "indirect_offense_failure",
        "reviewer_1",
        "reviewer_2",
        "review_agreement",
        "review_notes",
    ]:
        evidence[name] = ""

    return evidence


def build_review_sample(evidence: pd.DataFrame, per_word: int = 12) -> pd.DataFrame:
    """Create a deterministic, label-diverse sample for two-person review."""
    selected = []
    for word, group in evidence.groupby("search_word", sort=True):
        parts = []
        for _, label_group in group.groupby("gold_label", sort=True):
            parts.append(
                label_group.sample(n=min(len(label_group), max(1, per_word // 2)), random_state=42)
            )
        sample = pd.concat(parts).drop_duplicates("evidence_id")
        if len(sample) < per_word:
            remaining = group[~group["evidence_id"].isin(sample["evidence_id"])]
            if not remaining.empty:
                sample = pd.concat(
                    [
                        sample,
                        remaining.sample(
                            n=min(per_word - len(sample), len(remaining)), random_state=42
                        ),
                    ]
                )
        selected.append(sample.head(per_word))
    return pd.concat(selected, ignore_index=True)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "research_data" / "word_trace_evidence.csv",
    )
    parser.add_argument("--words", nargs="*", default=DEFAULT_WORDS)
    parser.add_argument("--review-per-word", type=int, default=12)
    args = parser.parse_args()

    evidence = build_evidence(args.workbook, args.words)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evidence.to_csv(args.output, index=False, encoding="utf-8-sig")
    review = build_review_sample(evidence, max(2, args.review_per_word))
    review_path = args.output.with_name("case_study_review.csv")
    review.to_csv(review_path, index=False, encoding="utf-8-sig")
    summary = (
        evidence.groupby(["search_word", "gold_label"], dropna=False).size().unstack(fill_value=0)
    )
    summary["total"] = summary.sum(axis=1)
    summary.to_csv(args.output.with_name("word_trace_summary.csv"), encoding="utf-8-sig")
    counts = evidence.groupby("search_word").size().sort_values(ascending=False)
    print(f"Saved {len(evidence):,} evidence rows to {args.output}")
    print(f"Saved {len(review):,} two-reviewer case-study rows to {review_path}")
    print(counts.to_string())


if __name__ == "__main__":
    main()
