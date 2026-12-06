"""Verify the private model and sustained local operation before a live demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "application" / "website"
sys.path.insert(0, str(WEBSITE))

from batch_service import classify_table  # noqa: E402
from config import Settings  # noqa: E402
from model_service import OffensiveLanguageClassifier  # noqa: E402
from two_branch_service import TwoBranchService  # noqa: E402


EXPECTED_WEIGHT_SHA256 = "E39E6368957AA3F7471110192AAFC667C1BC2AA9F6F6934E419C1ED37909DC24"
REFERENCE = WEBSITE / "review_outputs" / "two_branch_untouched_predictions.csv"
DEFAULT_OUTPUT = WEBSITE / "review_outputs" / "demo_preflight_report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("MODEL_DIR", WEBSITE / "models" / "marbertv2_experiment5")),
        help="Authorized local Experiment 5 model bundle",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--rows", type=int, default=1000, help="Sustained batch size")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require(1 <= args.rows <= 1000, "--rows must be between 1 and 1000")
    model_dir = args.model_dir.expanduser().resolve()
    weights = model_dir / "model.safetensors"
    require(weights.is_file(), f"Model weights are missing from {model_dir}")
    weight_hash = sha256(weights)
    require(weight_hash == EXPECTED_WEIGHT_SHA256, "Model weight checksum does not match the verified bundle")

    settings = Settings(model_dir=model_dir, device=args.device, max_rows=1000)
    service = OffensiveLanguageClassifier(settings)
    load_started = time.perf_counter()
    require(service.load(), f"Model failed to load: {service.reason}")
    load_seconds = time.perf_counter() - load_started
    require(service.load(), "A second load call unexpectedly changed model readiness")

    reference = pd.read_csv(REFERENCE)
    parity_rows = pd.concat(
        [
            reference[reference.sentence_prediction == "NOT"].head(1),
            reference[reference.sentence_prediction == "OFF"].head(1),
        ],
        ignore_index=True,
    )
    require(len(parity_rows) == 2, "Saved reference must include OFF and NOT predictions")
    parity_deltas = []
    for row in parity_rows.itertuples(index=False):
        result = service.predict(row.sentence)
        require(result["prediction"] == row.sentence_prediction, "Saved prediction parity failed")
        parity_deltas.append(abs(result["off_probability"] - row.sentence_off_probability))
    require(max(parity_deltas) <= 1e-4, "Saved probability parity exceeded tolerance")

    base = reference[["example_id", "sentence"]].copy()
    repeats = (args.rows + len(base) - 1) // len(base)
    sustained = pd.concat([base] * repeats, ignore_index=True).head(args.rows)
    sustained["row_id"] = range(args.rows)
    batch_started = time.perf_counter()
    classified = classify_table(sustained, "sentence", service)
    batch_seconds = time.perf_counter() - batch_started
    failures = int(classified.processing_error.fillna("").ne("").sum())
    require(len(classified) == args.rows and failures == 0, "Sustained batch produced missing or failed rows")
    require(classified.row_id.tolist() == list(range(args.rows)), "Sustained batch changed row order")

    two_branch = TwoBranchService(settings.two_branch_artifacts, service)
    require(two_branch.ready, two_branch.reason)
    supported = two_branch.predict("يا كلب لا تكلمني مرة ثانية", "كلب")
    fallback = two_branch.predict("أشكرك على مساعدتك وأحترم رأيك", "Auto-detect")
    require(supported["context_used"], "Supported-word context branch did not activate")
    require(not fallback["context_used"], "No-word fallback unexpectedly activated context")
    require(fallback["final_off_probability"] == fallback["sentence_off_probability"], "Fallback altered Branch 1")

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": service.model_info()["model_version"],
        "device": service.model_info()["device"],
        "weights_sha256": weight_hash,
        "checks": {
            "verified_bundle": "pass",
            "load_and_cached_reload": "pass",
            "saved_prediction_parity": "pass",
            "maximum_batch_row_count_and_order": "pass",
            "supported_word_context_activation": "pass",
            "unsupported_word_branch_1_fallback": "pass",
        },
        "measurements": {
            "model_load_seconds": round(load_seconds, 4),
            "parity_max_probability_delta": max(parity_deltas),
            "sustained_rows": args.rows,
            "sustained_seconds": round(batch_seconds, 4),
            "sustained_rows_per_second": round(args.rows / batch_seconds, 4),
            "sustained_failures": failures,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nDemo preflight passed. Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
