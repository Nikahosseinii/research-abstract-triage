"""Evaluate zero-shot topic triage on a small synthetic set."""
import argparse
import csv
import json
from pathlib import Path
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

LABELS = ["active inference", "generative modeling", "computer vision", "reinforcement learning"]
TEMPLATES = ["This research is about {}.", "The main topic of this abstract is {}."]
MODEL = "cross-encoder/nli-distilroberta-base"
parser = argparse.ArgumentParser(description="Evaluate on the included synthetic set")
parser.add_argument("--allow-download", action="store_true")
args = parser.parse_args()
with Path(__file__).with_name("evaluation.csv").open(encoding="utf-8", newline="") as f:
    data = list(csv.DictReader(f))
if not data or any(r["label"] not in LABELS or not r["text"].strip() for r in data):
    raise ValueError("Dataset is empty or has invalid labels or text")
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=not args.allow_download)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=not args.allow_download)
classifier = pipeline("zero-shot-classification", model=model, tokenizer=tokenizer, device=-1)
records = []
for row in data:
    outputs = [classifier(row["text"], candidate_labels=LABELS, hypothesis_template=t, multi_label=True) for t in TEMPLATES]
    maps = [dict(zip(o["labels"], o["scores"])) for o in outputs]
    means = {label: round(sum(m[label] for m in maps) / len(maps), 4) for label in LABELS}
    top = max(LABELS, key=lambda label: means[label])
    template_tops = [max(LABELS, key=lambda label: m[label]) for m in maps]
    records.append({"id": row["id"], "gold": row["label"], "predicted": top, "template_tops": template_tops, "scores": maps})
correct = sum(r["predicted"] == r["gold"] for r in records)
disagreements = sum(r["template_tops"][0] != r["template_tops"][1] for r in records)
by_class = {label: {"correct": sum(r["gold"] == label and r["predicted"] == label for r in records), "total": sum(r["gold"] == label for r in records)} for label in LABELS}
report = {"dataset": "evaluation.csv (synthetic)", "model": MODEL, "revision": getattr(model.config, "_commit_hash", None), "torch": torch.__version__, "transformers": transformers.__version__, "templates": TEMPLATES, "n": len(records), "correct": correct, "accuracy": correct / len(records), "template_disagreements": disagreements, "by_class": by_class, "cases": records}
print(json.dumps(report, indent=2))
