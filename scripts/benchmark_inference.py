import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(
    description="Measure local CPU inference latency, throughput, and memory use."
)
parser.add_argument("--model", type=Path, required=True, help="Saved sequence-classification model directory.")
parser.add_argument(
    "--output",
    type=Path,
    default=ROOT / "docs" / "final_report" / "evidence" / "inference_benchmark.json",
)
args = parser.parse_args()
MODEL = args.model.expanduser().resolve()
OUT = args.output.expanduser().resolve()
OUT.parent.mkdir(parents=True, exist_ok=True)

sentences = [
    "أختلف مع رأيك، لكنني أحترم وجهة نظرك",
    "يا كلب لا تكلمني مرة ثانية",
    "عندي كلب صغير يلعب في الحديقة",
    "هذا الكتاب مفيد وممتع جداً",
    "أنت إنسان وسخ ولا أحترمك",
    "القميص وسخ ويحتاج إلى الغسيل",
    "ابعد عن البنات يا منحرف",
    "درسنا اليوم مساحة شبه المنحرف",
]

process = psutil.Process(os.getpid())
rss0 = process.memory_info().rss
start = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True)
model.eval()
load_seconds = time.perf_counter() - start
rss_loaded = process.memory_info().rss


def run_batch(batch):
    encoded = tokenizer(
        batch,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**encoded).logits
        torch.softmax(logits, dim=-1)


# Warm-up removes one-time kernel and cache costs from steady-state measurements.
for _ in range(3):
    run_batch([sentences[0]])

single = []
peak_rss = rss_loaded
for i in range(20):
    t0 = time.perf_counter()
    run_batch([sentences[i % len(sentences)]])
    single.append(time.perf_counter() - t0)
    peak_rss = max(peak_rss, process.memory_info().rss)

batch8 = []
for _ in range(6):
    t0 = time.perf_counter()
    run_batch(sentences)
    batch8.append(time.perf_counter() - t0)
    peak_rss = max(peak_rss, process.memory_info().rss)

result = {
    "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
    "device": "CPU",
    "platform": platform.platform(),
    "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
    "logical_cpu_count": psutil.cpu_count(logical=True),
    "physical_cpu_count": psutil.cpu_count(logical=False),
    "torch_threads": torch.get_num_threads(),
    "system_ram_gib": psutil.virtual_memory().total / 2**30,
    "model_disk_mib": sum(p.stat().st_size for p in MODEL.iterdir() if p.is_file()) / 2**20,
    "model_load_seconds": load_seconds,
    "rss_before_load_mib": rss0 / 2**20,
    "rss_after_load_mib": rss_loaded / 2**20,
    "model_load_rss_increase_mib": (rss_loaded - rss0) / 2**20,
    "peak_process_rss_mib": peak_rss / 2**20,
    "single_sentence_runs": len(single),
    "single_latency_mean_ms": statistics.mean(single) * 1000,
    "single_latency_median_ms": statistics.median(single) * 1000,
    "single_latency_p95_ms": sorted(single)[int(0.95 * len(single)) - 1] * 1000,
    "single_throughput_sentences_per_second": 1 / statistics.mean(single),
    "batch_size": len(sentences),
    "batch_runs": len(batch8),
    "batch_latency_mean_ms": statistics.mean(batch8) * 1000,
    "batch_throughput_sentences_per_second": len(sentences) / statistics.mean(batch8),
    "max_length": 128,
    "note": "Steady-state local CPU inference after three warm-up requests; excludes browser rendering and network latency.",
}

OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
