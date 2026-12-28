Research Abstract Triage
An AI-assisted prototype inspired by research on generative models and active inference.
It ranks four research topics with Hugging Face zero-shot classification and compares two hypothesis templates.
Run: python triage.py [abstract.txt]
Use --self-test to check scoring logic with synthetic outputs; it is not a model benchmark.
The default uses cached model files only. --allow-download permits model files from Hugging Face.
Dependencies: Python, transformers and PyTorch. Default model: cross-encoder/nli-distilroberta-base.
Scores are not calibrated probabilities; labels and prompts affect results. Review outputs manually.
No training or benchmark results are claimed. Model inference still needs an end-to-end test in the target environment.
