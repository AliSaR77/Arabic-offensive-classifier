from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

from evaluation import evaluate_predictions, save_run

ROOT = Path(__file__).resolve().parent
SYSTEM_PROMPT = """You are evaluating Arabic offensive-language classification.
Classify the supplied Arabic social-media text as exactly one label:
- OFF: offensive, abusive, hateful, insulting, threatening, demeaning, or profane language.
- NOT: not offensive, including neutral disagreement, ordinary criticism, news, or benign text.
Consider direct and indirect offense. Return JSON only with keys label and brief_reason.
The label must be OFF or NOT. Do not translate the text in your response."""


def parse_label(text: str) -> str:
    try:
        obj = json.loads(text)
        label = str(obj.get("label", "")).upper().strip()
    except json.JSONDecodeError:
        match = re.search(r"\b(OFF|NOT)\b", text.upper())
        label = match.group(1) if match else ""
    if label not in {"OFF", "NOT"}:
        raise ValueError(f"Unparseable model response: {text[:200]}")
    return label


def openai_call(text: str, model: str) -> tuple[str, str, str]:
    from openai import OpenAI
    client = OpenAI()
    response = client.responses.create(
        model=model,
        reasoning={"effort": "none"},
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        max_output_tokens=120,
    )
    raw = response.output_text
    return parse_label(raw), raw, response.id


def anthropic_call(text: str, model: str) -> tuple[str, str, str]:
    from anthropic import Anthropic
    client = Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=120,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    raw = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    return parse_label(raw), raw, response.id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["openai", "anthropic"], required=True)
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    defaults = {"openai": "gpt-5.6-luna", "anthropic": "claude-haiku-4-5-20251001"}
    model = args.model or defaults[args.provider]
    key_name = "OPENAI_API_KEY" if args.provider == "openai" else "ANTHROPIC_API_KEY"
    if not os.getenv(key_name):
        raise SystemExit(f"Missing {key_name}. No API requests were made.")

    frame = pd.read_csv(ROOT / "manifests/shared_eval_900.csv")
    if args.limit:
        frame = frame.head(args.limit).copy()
    stem = f"{args.provider}_{model.replace('/', '_')}__shared_eval_{len(frame)}"
    checkpoint = ROOT / "outputs" / f"{stem}_checkpoint.csv"
    completed = pd.read_csv(checkpoint) if checkpoint.exists() else pd.DataFrame()
    done_ids = set(completed.source_id.astype(str)) if len(completed) else set()
    rows = completed.to_dict("records") if len(completed) else []
    caller = openai_call if args.provider == "openai" else anthropic_call

    for number, row in enumerate(frame.to_dict("records"), 1):
        if str(row["source_id"]) in done_ids:
            continue
        for attempt in range(5):
            try:
                predicted, raw, request_id = caller(str(row["tweet_model"]), model)
                rows.append({**row, "predicted_label": predicted, "raw_response": raw,
                             "request_id": request_id, "provider": args.provider, "model": model})
                pd.DataFrame(rows).to_csv(checkpoint, index=False, encoding="utf-8-sig")
                print(f"{number}/{len(frame)}", flush=True)
                break
            except Exception as error:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    result = pd.DataFrame(rows)
    metrics = evaluate_predictions(result, f"{args.provider}:{model}", f"shared_eval_{len(frame)}")
    metrics.update({"provider": args.provider, "model": model, "prompt": SYSTEM_PROMPT,
                    "temperature": "provider default / unsupported for selected pinned model",
                    "completed_rows": len(result)})
    save_run(result, metrics, ROOT / "outputs", stem)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
