# Hugging Face research abstract triage

An AI-assisted prototype that ranks four research topics using Hugging Face zero-shot classification. It is a screening aid, not an automated decision system. No model was trained or fine-tuned for this project.

## Method
The script scores four labels with cross-encoder/nli-distilroberta-base and compares two hypothesis templates. It sorts by mean score and reports the spread. Scores are not calibrated probabilities.

## Setup and use
Install Python, PyTorch and Transformers. The recorded run used PyTorch 2.11.0+cpu and Transformers 4.57.3.

- `pip install torch transformers==4.57.3`
- `python triage.py --allow-download`
- `python triage.py abstract.txt --allow-download`
- `python triage.py --self-test`

The model is loaded from cache by default. `--allow-download` permits downloads from Hugging Face. The self-test uses fabricated scores, not model inference. Omitting the input argument uses a synthetic demonstration; supply a UTF-8 file to analyze your own text.

## Evaluation
`evaluation.csv` has 12 hand-authored synthetic single-topic texts, three per class. They are not published abstracts or independently annotated. `evaluate.py` runs the model on CPU, selects the highest mean score and compares it with the assigned label.

`python -m unittest -v test_project`

`python evaluate.py --allow-download > results.json`

Three offline tests passed; they check empty input, synthetic scoring and dataset structure, not model quality. The stored results include per-case scores, package versions and the model revision. The scripts do not pin that revision, so later runs may differ.

## Recorded results and conclusion
On the synthetic set, 3 of 12 top predictions matched the assigned label (25%). A constant-label baseline also gets 3 of 12 on this balanced set. Correct counts: active inference 1/3, generative modeling 1/3, computer vision 0/3 and reinforcement learning 1/3. The two templates selected different top labels on 2 of 12 cases.

The run demonstrates an end-to-end workflow, but does not establish useful triage accuracy. This small artificial set cannot support claims about performance on real, multi-topic abstracts. Human review remains necessary. Next: evaluate on a larger, independently labeled collection of real abstracts with baselines, error analysis and multi-label cases.