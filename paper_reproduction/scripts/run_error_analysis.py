from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def group_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for value, part in frame.groupby(column, dropna=False, observed=False):
        errors = part.true_label.ne(part.predicted_label)
        offensive = part.true_label.eq("OFF")
        rows.append({
            "grouping": column,
            "value": value,
            "rows": len(part),
            "errors": int(errors.sum()),
            "error_rate": float(errors.mean()),
            "offensive_rows": int(offensive.sum()),
            "offensive_false_negatives": int((offensive & part.predicted_label.eq("NOT")).sum()),
            "offensive_fnr": float((part.loc[offensive, "predicted_label"] == "NOT").mean()) if offensive.any() else None,
        })
    return pd.DataFrame(rows)


def analyze(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(path)
    frame["character_length"] = frame.tweet_model.astype(str).str.len()
    frame["length_band"] = pd.qcut(frame.character_length, 4, duplicates="drop")
    groupings = [c for c in ["offense_type", "directness", "sentiment", "target", "group", "length_band"] if c in frame]
    summary = pd.concat([group_table(frame, column) for column in groupings], ignore_index=True)
    errors = frame[frame.true_label.ne(frame.predicted_label)].copy()
    if "off_probability" in errors:
        errors["error_confidence"] = errors.apply(
            lambda row: row.off_probability if row.predicted_label == "OFF" else 1 - row.off_probability, axis=1
        )
        errors = errors.sort_values("error_confidence", ascending=False)
    return summary, errors


def main():
    summaries, inventory = [], []
    for path in sorted(OUT.glob("*__mlma_full_predictions.csv")) + sorted(OUT.glob("*__shared_eval_900_predictions.csv")):
        name = path.name.replace("_predictions.csv", "")
        summary, errors = analyze(path)
        summary.insert(0, "run", name)
        errors.to_csv(OUT / f"{name}_errors.csv", index=False, encoding="utf-8-sig")
        summaries.append(summary)
        inventory.append({"run": name, "rows": len(pd.read_csv(path)), "errors": len(errors)})
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(OUT / "error_analysis_by_group.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(inventory).to_csv(OUT / "error_analysis_inventory.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
