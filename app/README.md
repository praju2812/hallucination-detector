# Clinical RAG Hallucination Checker (demo and API)

Research prototype from an MSc dissertation. Not a medical device and not for clinical use.

The app serves one detector: **G+C seed 44** (`runs/run_seed44_20261126_011515`). It is the G+C seed with the best
pooled clinical validation PR-AUC (PubMedQA + CovidQA validation, best epoch, from each run's `val_history.json`):

| run | seed | validation PR-AUC | threshold |
|---|---|---|---|
| run_seed42_20261125_190129 | 42 | 0.4673 | 0.15 |
| run_seed43_20261125_220828 | 43 | 0.4937 | 0.15 |
| run_seed44_20261126_011515 | 44 | 0.5159 | 0.10 |

The threshold is the run's own (`metrics.json["threshold"]`, tuned on the same pooled validation rows). The app
refuses a run that is not G+C. Everything shown about the model (threshold, tuned-on sources, test results) is read
from the run's files and `results/rq2/run_seed44_20261126_011515.json`, not typed.

The output is a hallucination score between 0 and 1, not a calibrated probability. Scores at or above the
threshold are flagged.

## Run locally (repo root)

```bash
pip install -r requirements-app.txt
```

```bash
python -m app.app
```

Open http://127.0.0.1:7860. The run folder needs `config_snapshot.json`, `metrics.json`, `best.pt` and (optional)
`val_history.json`. Other options: `--run-dir`, `--checkpoint`, `--hub-repo`, `--results-json` (or the `HD_*`
environment variables listed in `app/app.py`); `HD_DISABLE_NLI=1` hides the sentence-level check.

## Page

- Example buttons (2x2) above the input fields, named by what each shows ("1 · Faithful answer, correctly
  cleared", ..., "4 · Hallucinated answer, missed"; worded from the RAGBench label and the saved score). After an
  example is checked, a line under the verdict gives its RAGBench label and whether the checker agrees; editing
  any field removes it.
- Verdict: "Not flagged" or "Flagged: likely hallucinated" (icon and text), a note that the low threshold also
  flags some faithful answers, the score on a bar against the threshold, one sentence explaining the threshold,
  and the time taken.
- "Explain with sentence-level check": runs a separate sentence-checking model (the Phase 6 NLI baseline,
  `src.inference.explain_nli`) and shows a table with one row per response sentence (support 0-1, note, sentence);
  the weakest sentence, which decides the NLI verdict, is highlighted and labelled "weakest".
- Inputs over 1,024 tokens are trimmed as in training (`fit_first`); the page says so.
- "About this model" (closed by default): model and training data in plain language, threshold source, this
  checkpoint's clean test results, limitations; file paths, git SHA, the results file and the NLI model id under
  "Technical details".
- "What's next (planned, not built)" (closed by default): possible future work.
- "Use the API": the `gradio_client` call and the input/output schema.

## Examples

Four example buttons, read from `app/examples.json`, written by `python -m scripts.select_demo_examples`. The rule
was fixed before looking at the rows and uses seed 44's saved test predictions (`predictions.jsonl`):

- Pool: clean clinical test rows (`data/clinical/test.jsonl`) from PubMedQA with a context under 250 words (158 rows).
- Rule 1: label faithful, score below the threshold; the lower-median score.
- Rule 2: label hallucinated, score at or above the threshold; the lower-median score.
- Rule 3: the score closest to the threshold with |score - threshold| >= 0.005 (any label). The margin keeps the
  pick clearly on one side, so small score differences between devices cannot flip its verdict.
- Rule 4: label hallucinated, score below the threshold (a miss); the lower-median score.
- Rules run in order; each excludes rows already picked. Ties break on `row_key`. If a rule finds no row the
  script stops; the source and word limit are never relaxed.

| example | rule | row_key | line in `data/clinical/test.jsonl` | RAGBench label | saved score |
|---|---|---|---|---|---|
| 1 | faithful answer, correctly cleared | `79223a0c71fa2910a7c49820ccaa7ef7913c10ba#0` | 105 | faithful | 0.0310 |
| 2 | hallucinated answer, correctly flagged | `7a87c4e3de60440069ee8374dfc34c5959860d3b#0` | 422 | hallucinated | 0.5120 |
| 3 | faithful answer, flagged by mistake (closest to the threshold, gap >= 0.005) | `b1bd013111ec90358725887ea15604b2ddd95b94#0` | 427 | faithful | 0.1051 (flagged) |
| 4 | hallucinated answer, missed | `8f69af04d736c4d9845449b88751395761f1821e#0` | 208 | hallucinated | 0.0464 |

Examples 1 and 2 are correct by construction: they do not represent the model's accuracy. Example 4 is a
failure (a hallucination the model does not flag); example 3 is a faithful answer that is flagged (a false
positive), which the low threshold makes more likely.
For accuracy, see the test results under "About this model" and `results/rq2.md`.

The labels are RAGBench's, which come from an LLM annotator, so they can themselves be wrong. The example rows are
from [RAGBench](https://huggingface.co/datasets/rungalileo/ragbench) (CC BY 4.0), PubMedQA subset.

## API

`/score` is unchanged since Phase 7: same inputs, same outputs.

```python
from gradio_client import Client
Client("http://127.0.0.1:7860/").predict("question", "context", "response", False, api_name="/score")
# -> (score, label text, details dict with prob, label, threshold, model_id[, nli])
```

## Deploy to a Space

1. Model repo (public) with the run's files:

```bash
huggingface-cli upload <user>/<model-repo> runs/run_seed44_20261126_011515/best.pt best.pt
```

```bash
huggingface-cli upload <user>/<model-repo> runs/run_seed44_20261126_011515/config_snapshot.json config_snapshot.json
```

```bash
huggingface-cli upload <user>/<model-repo> runs/run_seed44_20261126_011515/metrics.json metrics.json
```

```bash
huggingface-cli upload <user>/<model-repo> runs/run_seed44_20261126_011515/val_history.json val_history.json
```

2. Space folder (Gradio SDK). Only the code and files the app reads, no data:

```bash
mkdir -p space/src space/scripts space/app space/utils space/results/rq2 space/results/nli/DeBERTa-v3-large-mnli-fever-anli-ling-wanli && cp src/__init__.py src/encoding.py src/inference.py src/metrics.py src/model.py src/nli.py src/rq1.py src/train.py src/data.py space/src/ && cp scripts/score_nli.py space/scripts/ && cp app/__init__.py app/app.py app/examples.json space/app/ && cp app/requirements-space.txt space/requirements.txt && cp results/nli/DeBERTa-v3-large-mnli-fever-anli-ling-wanli/metrics.json space/results/nli/DeBERTa-v3-large-mnli-fever-anli-ling-wanli/ && cp results/rq2/run_seed44_20261126_011515.json space/results/rq2/ && cp utils/__init__.py utils/io.py space/utils/
```

   `space/README.md` must start with this front matter:

```yaml
---
title: Clinical RAG Hallucination Checker (research prototype)
sdk: gradio
sdk_version: 6.32.0
app_file: app/app.py
python_version: "3.12"
---
```

3. In the Space settings set `HD_HUB_REPO=<user>/<model-repo>` and
   `HD_RESULTS_JSON=results/rq2/run_seed44_20261126_011515.json` (the Hub download folder is not named after the
   run). Optionally `HD_DISABLE_NLI=1` (DeBERTa-v3-large on the free CPU is slow and adds ~1.7 GB of RAM).
4. Push `space/` to the Space repo. Start-up time (download + load) is printed in the Space logs.

Hardware: the free Space CPU is not the machine the latency numbers in `results/latency/` were measured on;
do not quote Space timings as RQ3 results.
