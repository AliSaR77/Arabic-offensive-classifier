from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
WORKBOOK = Path(r"C:\Users\Alise\Downloads\SDP2_Final_Project_Datasets.xlsx")
PREPROCESSED_WORKBOOK = Path(r"C:\Users\Alise\Downloads\SDP2_Final_Preprocessed_Datasets.xlsx")
SEED = 42


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    train = pd.read_excel(WORKBOOK, sheet_name="Training_Master")
    external = pd.read_excel(WORKBOOK, sheet_name="MLMA_External_Test")
    mlma_detail = pd.read_excel(PREPROCESSED_WORKBOOK, sheet_name="MLMA_Arabic")
    assert len(train) == 20820 and len(external) == 3346
    assert set(train.binary) == {"NOT", "OFF"} and set(external.binary) == {"NOT", "OFF"}
    assert train.tweet_model.notna().all() and external.tweet_model.notna().all()
    assert not train.tweet_model.duplicated().any() and not external.tweet_model.duplicated().any()
    assert set(train.tweet_model).isdisjoint(set(external.tweet_model))

    train = train.copy()
    train["row_id"] = range(len(train))
    tr, temp = train_test_split(train, test_size=0.20, random_state=SEED, stratify=train.binary)
    va, te = train_test_split(temp, test_size=0.50, random_state=SEED, stratify=temp.binary)
    manifests = ROOT / "manifests"
    manifests.mkdir(exist_ok=True)
    for name, frame in [("train", tr), ("validation", va), ("internal_test", te)]:
        frame.sort_values("row_id").to_csv(manifests / f"{name}.csv", index=False, encoding="utf-8-sig")

    detail_columns = ["HITId", "sentiment", "directness", "annotator_sentiment", "target", "group"]
    external = external.merge(
        mlma_detail[detail_columns], left_on="source_id", right_on="HITId", how="left", validate="one_to_one"
    ).drop(columns="HITId")
    assert external[["sentiment", "directness", "target", "group"]].notna().all().all()
    external = external.rename(columns={"binary": "true_label"}).copy()
    external.to_csv(manifests / "mlma_full.csv", index=False, encoding="utf-8-sig")
    shared = (
        external.groupby("offense_type", group_keys=False)
        .sample(n=300, random_state=SEED)
        .sort_values(["offense_type", "source_id"])
    )
    shared.to_csv(manifests / "shared_eval_900.csv", index=False, encoding="utf-8-sig")

    protocol = {
        "created": "2026-10-03",
        "source_workbook": str(WORKBOOK),
        "source_sha256": sha256(WORKBOOK),
        "random_seed": SEED,
        "training_split": {"train": len(tr), "validation": len(va), "internal_test": len(te)},
        "external_full_rows": len(external),
        "shared_evaluation_rows": len(shared),
        "shared_sampling": "300 rows from each MLMA offense_type using pandas sample(random_state=42)",
        "primary_metric": "Macro F1",
        "secondary_metrics": ["accuracy", "NOT precision/recall/F1", "OFF precision/recall/F1", "confusion matrix", "direct FNR", "indirect FNR"],
        "leakage_rule": "No exact normalized tweet_model overlap between training and MLMA",
    }
    (ROOT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
