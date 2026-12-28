"""Research abstract triage: compare zero-shot topic scores across prompts."""
import argparse
import json
from pathlib import Path

LABELS = ["active inference", "generative modeling", "computer vision", "reinforcement learning"]
TEMPLATES = ["This research is about {}.", "The main topic of this abstract is {}."]
DEMO = "We compare a diffusion model with active inference in a controlled network experiment."

parser = argparse.ArgumentParser(description="Compare topic scores across two zero-shot prompts.")
parser.add_argument("input", nargs="?", help="UTF-8 text file; omit to use a synthetic demo")
parser.add_argument("--model", default="cross-encoder/nli-distilroberta-base")
# parser.add_argument("--model", default="cross-encoder/nli-distilroberta-base")
parser.add_argument("--allow-download", action="store_true", help="Allow model files to be downloaded")
parser.add_argument("--self-test", action="store_true", help="Test scoring with synthetic outputs")
args = parser.parse_args()
abstract = Path(args.input).read_text(encoding="utf-8").strip() if args.input else DEMO
if not abstract: parser.error("Input is empty")

if args.self_test:
    outputs = [{"labels": LABELS, "scores": [0.8, 0.6, 0.3, 0.1]}, {"labels": LABELS[::-1], "scores": [0.2, 0.4, 0.5, 0.7]}]
else:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=not args.allow_download)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=not args.allow_download)
    classifier = pipeline("zero-shot-classification", model=model, tokenizer=tokenizer)
    outputs = [classifier(abstract, candidate_labels=LABELS, hypothesis_template=t, multi_label=True) for t in TEMPLATES]
scores = [dict(zip(o["labels"], o["scores"])) for o in outputs]
if args.self_test: assert scores[0][LABELS[0]] == 0.8 and scores[1][LABELS[0]] == 0.7
rows = [{"label": label, "scores": [round(s[label], 4) for s in scores], "mean": round(sum(s[label] for s in scores) / len(scores), 4), "spread": round(max(s[label] for s in scores) - min(s[label] for s in scores), 4)} for label in LABELS]
rows.sort(key=lambda row: row["mean"], reverse=True)
result = {"mode": "synthetic self-test" if args.self_test else "model inference", "model": args.model, "templates": TEMPLATES, "scores_are_calibrated": False, "topics": rows}
print(json.dumps(result, indent=2))
