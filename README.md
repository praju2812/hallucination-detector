# Hallucination detector for RAG responses

A supervised faithfulness detector: a ModernBERT cross-encoder that scores how likely a retrieval-augmented
generation (RAG) response is to be unsupported by its retrieved context. It is trained on general data
(RAGTruth and HaluEval) and evaluated on clinical RAG data (RAGBench PubMedQA and CovidQA, MedHallu).

## Try the demo

The demo checks whether a RAG response says things its retrieved context does not support, using the G+C detector
(seed 44, threshold 0.10), whose weights download from the
[Hugging Face Hub](https://huggingface.co/Prajakta2812/hallucination-detector-gc-seed44) on first start. From the
repository root:

```bash
pip install -r requirements-app.txt
```

```bash
HD_HUB_REPO=Prajakta2812/hallucination-detector-gc-seed44 HD_RESULTS_JSON=results/rq2/run_seed44_20261126_011515.json python -m app.app
```

Then open http://127.0.0.1:7860. Research prototype, not for clinical use. Details and options:
[app/README.md](app/README.md).

Research questions:

- **RQ1 Transfer.** How well does the general model (G, trained on RAGTruth + HaluEval) detect hallucinations
  in clinical RAG responses?
- **RQ2 Adaptation.** Does clinical training data (C: clinical only; G+C: general + clinical) close the gap,
  and does it cost general performance?
- **RQ3 Deployment.** How does the supervised detector compare with a zero-shot NLI baseline and an LLM judge
  on accuracy, latency and cost?

## Headline results

All numbers below are copied from the linked reports. Trained models: mean ± SD over seeds 42, 43, 44.
Clinical sources use the clean clinical test set: test rows that share a question or an 8+ word passage with
the training data are removed (the full test set is reported alongside in each report).

**RQ1 and RQ2: G, C and G+C per source** ([results/rq1_G.md](results/rq1_G.md), [results/rq2.md](results/rq2.md))

| Source (test set) | Prevalence | AUROC G | AUROC C | AUROC G+C | PR-AUC G | PR-AUC C | PR-AUC G+C |
|---|---|---|---|---|---|---|---|
| RAGTruth (test) | 20.2% (364 / 1800) | 0.7609 ± 0.0148 | 0.5496 ± 0.0267 | 0.7851 ± 0.0042 | 0.4813 ± 0.0280 | 0.2281 ± 0.0220 | 0.4934 ± 0.0162 |
| PubMedQA (clean) | 28.4% (148 / 522) | 0.6007 ± 0.0143 | 0.7128 ± 0.0297 | 0.7412 ± 0.0078 | 0.3766 ± 0.0094 | 0.5078 ± 0.0416 | 0.5338 ± 0.0049 |
| CovidQA (clean) | 19.0% (20 / 105) | 0.5827 ± 0.1038 | 0.5563 ± 0.0842 | 0.5982 ± 0.0505 | 0.3020 ± 0.1092 | 0.3010 ± 0.0869 | 0.3413 ± 0.0397 |
| MedHallu (clean) | 50.0% (999 / 1998) | 0.5700 ± 0.0839 | 0.9840 ± 0.0090 | 0.9891 ± 0.0016 | 0.5792 ± 0.0890 | 0.9862 ± 0.0084 | 0.9911 ± 0.0008 |

Near-perfect MedHallu scores for C and G+C are flat across difficulty levels and probably reflect the dataset's
synthetic construction rather than clinical skill (see the dissertation).

**RQ3: NLI baseline** ([results/nli_baseline.md](results/nli_baseline.md)). Zero-shot
DeBERTa-v3-large NLI, AUROC: RAGTruth test 0.7186, clean PubMedQA 0.6244, clean CovidQA 0.7065, clean MedHallu 0.6392.

**RQ3: LLM judge on 405 shared rows** ([results/judge.md](results/judge.md)). Qwen2.5-14B (Ollama, Q4_K_M)
against the other methods on the same rows (the 400-row latency sample plus 5 clean CovidQA rows), AUROC:

| Stratum | Prevalence | Judge | G | C | G+C | NLI |
|---|---|---|---|---|---|---|
| RAGTruth | 0.160 (16 / 100) | 0.776 | 0.820 ± 0.010 | 0.426 ± 0.127 | 0.811 ± 0.021 | 0.710 |
| PubMedQA | 0.270 (27 / 100) | 0.732 | 0.622 ± 0.016 | 0.700 ± 0.063 | 0.725 ± 0.021 | 0.587 |
| CovidQA | 0.190 (20 / 105) | 0.781 | 0.583 ± 0.104 | 0.556 ± 0.084 | 0.598 ± 0.051 | 0.706 |
| MedHallu | 0.520 (52 / 100) | 0.928 | 0.584 ± 0.040 | 0.982 ± 0.016 | 0.980 ± 0.008 | 0.691 |

Judge comparisons were added after the main analysis and are secondary; see [results/judge.md](results/judge.md).

**RQ3: latency and cost** ([results/latency/](results/latency), [results/judge.md](results/judge.md)). Median
latency per request, batch size 1, over the 400-row sample: G 0.053 s on a T4 GPU ($0.0088 per 1,000
requests at the AWS on-demand price recorded in the file), NLI 0.380 s on a T4 ($0.111 per 1,000), judge 9.41 s
on an Apple M2 GPU (not priced). On the M2 CPU: G 0.192 s, NLI 1.395 s.

**Paired comparisons** ([results/paired_bootstrap.md](results/paired_bootstrap.md)). Paired cluster bootstrap
(B = 2000) of AUROC differences, the four comparisons fixed before the run:

| Comparison | Test set | Difference [95% CI] |
|---|---|---|
| G+C - G | PubMedQA (clean) | +0.1406 [+0.0741, +0.2049] |
| NLI - G | PubMedQA (clean) | +0.0237 [-0.0417, +0.0915] |
| G+C - G | RAGTruth (test) | +0.0241 [+0.0096, +0.0394] |
| NLI - G | RAGTruth (test) | -0.0424 [-0.0804, -0.0022] |

**Figures** ([results/figures/](results/figures)): [study design](results/figures/study_design.png), [RQ1 transfer](results/figures/rq1_transfer_auroc.png),
[RQ2 adaptation](results/figures/rq2_adaptation.png) (also as [point ranges](results/figures/rq2_pointrange.png)),
[RQ3 accuracy vs latency](results/figures/rq3_frontier.png), [paired differences](results/figures/paired_forest.png),
[input lengths](results/figures/input_lengths.png), [G score distributions](results/figures/g_score_distributions.png),
[per-request latency](results/figures/latency_box.png)
(PDF versions alongside). An index of every results file and the script that wrote it is in
[results/README.md](results/README.md).

## Quick check (no GPU, no checkpoints)

Every per-row prediction, run folder and latency measurement behind the results is committed, so the reports
and figures can be rebuilt on a laptop CPU without training or rescoring anything. From the repository root:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements-figures.txt
```

```bash
python -m pytest tests/
```

```bash
python scripts/mvp_check.py
```

```bash
python -m scripts.report_rq1
```

```bash
python -m scripts.report_rq2
```

```bash
python -m scripts.report_nli
```

```bash
python -m scripts.report_paired_bootstrap
```

```bash
python -m scripts.report_judge
```

```bash
python -m scripts.make_figures
```

```bash
python -m scripts.make_study_design
```

These regenerate every reported table and figure (`results/rq1_G.md`, `rq2.md`, `nli_baseline.md`,
`paired_bootstrap.md`, `judge.md` with their JSON files, and `results/figures/`) from committed files, in
place; `git diff` should then show changes only in the provenance fields each output records (git commit,
dirty flag, creation time).
`requirements-figures.txt` includes `requirements.txt`.

## Repository layout

```
app/          Gradio demo and API (app.py), with its own README
configs/      training configs: base.yaml (G), c.yaml (C), gc.yaml (G+C), test_config.yaml (smoke test only)
data/         processed datasets: unified/ (v1 general), unified_v2/ (general with query, used for training), clinical/
results/      reports (.md), metrics and predictions (.json, .jsonl), latency, figures; indexed in results/README.md
runs/         training run folders (config snapshot, metrics, predictions, validation history); checkpoints not committed
scripts/      dataset builds, scoring, reports, latency, figures, analyses (analysis/) and raw-data checks (data_checks/)
src/          library code: data loading, encoding, model, training, metrics, inference, NLI, judge, bootstrap
tests/        pytest suite
utils/        shared I/O helpers
```

## Setup

Python 3.12 (local runs; the Kaggle runs used the Kaggle image's Python 3.13). From the repository root:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

| File | For | Contents |
|---|---|---|
| `requirements.txt` | training, scoring, reports, tests | torch, transformers 5.22.2, scikit-learn, pysbd and others; what the Kaggle runs installed |
| `requirements-data.txt` | building the clinical dataset (`scripts/build_clinical.py`) | `requirements.txt` + datasets 5.0.0 |
| `requirements-app.txt` | the demo (`app/app.py`) | `requirements.txt` + gradio 6.32.0 |
| `requirements-figures.txt` | the figures (`scripts/make_figures.py`) | `requirements.txt` + matplotlib 3.11.2 |

All commands below run from the repository root as modules (`python -m ...`).

## Reproducing the results

Every processed dataset, run folder (without checkpoints), prediction file and report is committed, so each
step can be re-run on its own from the committed inputs. In order:

### 1. Data

General data (RAGTruth + HaluEval). Clone [RAGTruth](https://github.com/ParticleMedia/RAGTruth) into
`data/raw/RAGTruth/` and [HaluEval](https://github.com/RUCAIBox/HaluEval) into `data/raw/HaluEval/`, then:

```bash
python -m scripts.build_dataset --ragtruth-response data/raw/RAGTruth/dataset/response.jsonl --ragtruth-source data/raw/RAGTruth/dataset/source_info.jsonl --halueval data/raw/HaluEval/data/qa_data.json --out-dir data/unified_v2 --v1-dir data/unified --seed 42
```

Splits are group-based (`group_id`), so rows sharing a context never fall in different splits. The build checks
that its rows and splits match `data/unified/` before writing.

Clinical data (RAGBench PubMedQA and CovidQA, MedHallu; downloaded from the Hugging Face Hub at pinned revisions):

```bash
pip install -r requirements-data.txt
```

```bash
python -m scripts.build_clinical
```

This writes `data/clinical/` (train, val, clean test, full test, removed rows, build report).

### 2. Training (Kaggle, T4 GPU)

Each run is a Kaggle notebook with a T4 GPU; the notebooks used for the reported runs (outputs cleared) are in
[notebooks/kaggle/](notebooks/kaggle).
Outputs must go under `/kaggle/working/`. The cells, in order:

```
!git clone https://github.com/praju2812/hallucination-detector.git /kaggle/working/repo
%cd /kaggle/working/repo
!git checkout <git_sha>
!pip install -q -r requirements.txt
```

`<git_sha>` pins the code to the commit a reported run was trained at, as recorded in
`runs/<run>/config_snapshot.json` (`git_sha`): `266b0b3` for the G runs, `525c33c` for the C and G+C runs.

Optional smoke run on tiny data (never reported; use `--base configs/c.yaml` or `configs/gc.yaml` for C or G+C):

```
!python -m scripts.make_smoke_config --out /kaggle/working/smoke.yaml --out-dir /kaggle/working/smoke
!python -m src.train --config /kaggle/working/smoke.yaml
```

Reported runs, one per seed (42, 43, 44) and config (`configs/base.yaml` for G, `configs/c.yaml` for C,
`configs/gc.yaml` for G+C):

```
!python -m src.train --config configs/base.yaml --seed 42 --out-dir /kaggle/working/runs
```

Each run writes `/kaggle/working/runs/run_seed<seed>_<timestamp>/` (checkpoint, config snapshot with git SHA,
metrics, predictions, validation history). Download the folders into `runs/`.

Measured T4 wall time per seed (`results/kaggle_logs/wall_times_G.json`, `wall_times_C.json`,
`wall_times_GC.json`): G 4,409 to 4,424 s (about 74 min), C 7,109 to 7,178 s (about 2.0 h), G+C 11,206 to
11,220 s (about 3.1 h).

Per-source summary of the G runs:

```bash
python -m scripts.summarize_runs runs --experiment G --out results/phase2_G.md
```

### 3. Scoring

G on the clinical validation and full test sets, once per G run (needs `runs/<run>/best.pt`):

```bash
python -m scripts.score_rq1 --run-dir runs/run_seed42_20261120_225509 --parity 100
```

(repeat with `runs/run_seed43_20261121_000845` and `runs/run_seed44_20261121_012213`). C and G+C are scored on
the clinical and general test sets during training, so they need no separate step.

Zero-shot NLI baseline (the reported run used a T4 GPU):

```bash
python -m scripts.score_nli
```

LLM judge, with a local [Ollama](https://ollama.com) server running (`ollama serve`) and the model pulled
(`ollama pull qwen2.5:14b`). The judge rows are built from the committed latency sample
`results/latency/sample_seed42.jsonl`. Both passes resume if interrupted:

```bash
python -m scripts.score_judge --pass main
```

```bash
python -m scripts.score_judge --pass determinism
```

### 4. Reports

```bash
python -m scripts.report_rq1
```

```bash
python -m scripts.report_rq2
```

```bash
python -m scripts.report_nli
```

```bash
python -m scripts.report_paired_bootstrap
```

```bash
python -m scripts.report_judge
```

These write `results/rq1_G.md`, `results/rq2.md`, `results/nli_baseline.md`, `results/paired_bootstrap.md` and
`results/judge.md`, with their JSON files. `report_judge` also writes the judge latency file
`results/latency/judge_m2-metal.json` from the judge's recorded request timings.

Truncation at the 1,024-token input length (`results/phase1_truncation.md`, `results/truncation_clinical.md`):

```bash
python -m scripts.report_truncation --config configs/base.yaml --data-dir data/unified_v2
```

```bash
python -m scripts.report_truncation --config configs/base.yaml --data-dir data/clinical
```

Per-row encoded input lengths for every split (`results/analysis_2026-12-02/input_lengths.jsonl.gz` and `.md`):

```bash
python -m scripts.analysis.input_lengths
```

### 5. Latency

All methods are timed on the same committed 400-row sample, one request at a time. On a local CPU (the
reported runs used an Apple M2):

```bash
python -m scripts.measure_latency --method g --device cpu --checkpoint runs/run_seed43_20261121_000845/best.pt --tag m2-cpu
```

```bash
python -m scripts.measure_latency --method nli --device cpu --tag m2-cpu
```

On a Kaggle T4 (with cost per 1,000 requests from a stated hourly price), print the notebook cells:

```bash
python -m scripts.measure_latency --print-kaggle
```

Each output file records the exact command, hardware, sample sha1 and git SHA it was produced with.

### 6. Figures

Run after the reports and latency files exist:

```bash
pip install -r requirements-figures.txt
```

```bash
python -m scripts.make_figures
```

```bash
python -m scripts.make_study_design
```

This writes `results/figures/` (PDF and 300-dpi PNG per figure, plus `manifest.json` listing every input file
with its sha1 and every plotted value). Every plotted value is read from the committed results files.

## Demo and API

The Clinical RAG Hallucination Checker (`app/app.py`, Gradio) serves the **G+C** detector, seed 44
(`runs/run_seed44_20261126_011515`), the G+C seed with the best pooled clinical validation PR-AUC (0.5159), at that
run's own threshold (0.10). It shows a verdict ("Not flagged" / "Flagged: likely hallucinated"), the hallucination
score against the threshold, an optional sentence-level check with the NLI baseline, four example rows from the
clean PubMedQA test set, and the checkpoint's test results read from `results/rq2/`. The score is not a calibrated
probability.

To install and start it with the weights from the Hugging Face Hub, see [Try the demo](#try-the-demo). Checkpoints
are not committed, so a plain `python -m app.app` works only if `runs/run_seed44_20261126_011515/best.pt` is present
locally (or pass the weights with `--checkpoint`). The `/score` endpoint is unchanged
from the earlier demo and is callable from Python (`gradio_client` is installed with gradio). The question, context
and response below are illustrative input, not taken from the datasets:

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860/")
# Illustrative input
prob, label, details = client.predict(
    "What is the first-line treatment for type 2 diabetes?",          # question
    "Metformin is recommended as first-line therapy for most adults.",  # retrieved context
    "Insulin is the first-line treatment.",                           # response to check
    False,                                                            # also score with the NLI baseline
    api_name="/score",
)
# prob: hallucination score between 0 and 1
# details: {"prob", "label", "threshold", "model_id"} (plus "nli" when requested)
```

The example rule, the four row ids and all run options are in [app/README.md](app/README.md).
This is a research prototype, not a clinical tool.

## Testing

```bash
python -m pytest tests/
```

```bash
python scripts/mvp_check.py
```

`mvp_check.py` is a read-only audit of the committed data, runs and results (data splits, input encoding,
seed runs, RQ1 and RQ2 metrics, NLI baseline); every line should read PASS.

## Data sources and licences

| Resource | Used for | Licence |
|---|---|---|
| [RAGTruth](https://github.com/ParticleMedia/RAGTruth) | general training and test data | MIT |
| [HaluEval](https://github.com/RUCAIBox/HaluEval) (QA subset) | general training and test data | MIT |
| [RAGBench](https://huggingface.co/datasets/rungalileo/ragbench) (PubMedQA, CovidQA) | clinical data | CC BY 4.0 |
| [MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu) | clinical data | MIT |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | base encoder | Apache 2.0 |
| [DeBERTa-v3-large NLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | NLI baseline | MIT |
| [Qwen2.5-14B](https://ollama.com/library/qwen2.5) (via Ollama) | LLM judge | Apache 2.0 |

The files in `data/` are derived from these datasets and remain under their original licences; RAGBench-derived
rows require attribution to the RAGBench authors.

## AI assistance

The study design, methods and evaluation decisions are the author's. The author wrote the core logic of several
modules (for example the RQ1 metrics, checkpoint loading and the cluster bootstrap) from specifications and tests,
and directed, reviewed, tested and verified all code. Claude Code (Anthropic) assisted with implementing the
remaining code, the test suites and the documentation; Claude (Anthropic) was used for planning and for reviewing
methods and results.

## Licence

MIT; see [LICENSE](LICENSE).
