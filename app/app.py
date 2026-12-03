"""Clinical RAG Hallucination Checker: Gradio demo and API over src.inference.score (research prototype).

Serves the G+C detector only. Default run: G+C seed 44 (runs/run_seed44_20261126_011515), the G+C seed with
the best pooled clinical validation PR-AUC (PubMedQA + CovidQA val: 0.4673 / 0.4937 / 0.5159 for seeds
42 / 43 / 44, from each run's val_history.json). Its threshold is its own metrics.json["threshold"].

Local, one command from the repo root:
    python -m app.app
Hugging Face Space: see app/README.md.

Which run is served (first match wins):
    --run-dir / HD_RUN_DIR (+ --checkpoint / HD_CHECKPOINT)   a local run folder (must be G+C)
    --hub-repo / HD_HUB_REPO                                   a Hub model repo holding the run's files
    default                                                    APP_DEFAULT_RUN_DIR
Test results shown under "About this model": --results-json / HD_RESULTS_JSON, default results/rq2/<run>.json.
NLI (Phase 6 baseline) is loaded only on the first request that asks for it; HD_DISABLE_NLI=1 hides it.

API: endpoint "/score", unchanged since Phase 7 (inputs question, context, response, use_nli;
outputs prob, label text, details dict).
    from gradio_client import Client
    Client("http://127.0.0.1:7860/").predict("question", "context", "response", False, api_name="/score")
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

if __package__ in (None, ""):                         # `python app/app.py` (how a Space starts it)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr

from src.encoding import INPUT_FORMAT
from src.inference import DISCLAIMER, describe_model, explain_nli, load_detector, load_nli, score
from src.nli import MODEL_ID as NLI_MODEL_ID

APP_DEFAULT_RUN_DIR = "runs/run_seed44_20261126_011515"
SERVED_EXPERIMENT = "G+C"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_PATH = os.path.join(APP_DIR, "examples.json")
PRODUCT_NAME = "Clinical RAG Hallucination Checker"

# /score API output text (unchanged; the UI uses its own wording below)
LABEL_TEXT = {1: "hallucinated (unsupported by the context)", 0: "faithful (supported by the context)"}
HUB_FILES = ("config_snapshot.json", "metrics.json", "best.pt")
HUB_OPTIONAL_FILES = ("val_history.json",)

SOURCE_NAMES = {"ragbench_pubmedqa": "PubMedQA", "ragbench_covidqa": "CovidQA", "medhallu": "MedHallu",
                "ragtruth": "RAGTruth", "halueval": "HaluEval"}
CLINICAL_TEST = ["ragbench_pubmedqa", "ragbench_covidqa", "medhallu"]

CSS = """
.hc-verdict {border: 2px solid; border-radius: 12px; padding: 14px 16px; display: flex; gap: 12px;
             align-items: center; color: var(--body-text-color);}
.hc-verdict .hc-icon {font-size: 1.8rem; line-height: 1;}
.hc-verdict .hc-title {font-size: 1.25rem; font-weight: 700;}
.hc-verdict .hc-sub {font-size: 0.95rem; opacity: 0.85;}
.hc-ok {border-color: #2e7d32; background: rgba(46, 125, 50, 0.12);}
.hc-flag {border-color: #c2410c; background: rgba(194, 65, 12, 0.14);}
.hc-empty {border-color: var(--border-color-primary); border-style: dashed;}
.hc-bar-label {display: flex; justify-content: space-between; font-size: 0.95rem; margin-bottom: 4px;
               color: var(--body-text-color);}
.hc-track {position: relative; height: 16px; border-radius: 8px; background: var(--background-fill-secondary);
           border: 1px solid var(--border-color-primary); overflow: visible;}
.hc-fill {height: 100%; border-radius: 8px;}
.hc-fill.hc-ok-fill {background: #2e7d32;} .hc-fill.hc-flag-fill {background: #c2410c;}
.hc-marker {position: absolute; top: -5px; bottom: -5px; width: 3px; background: var(--body-text-color);}
.hc-scale {position: relative; height: 1.2em; font-size: 0.8rem; opacity: 0.8; margin-top: 4px;
           color: var(--body-text-color);}
.hc-scale span {position: absolute; top: 0; white-space: nowrap;}
.hc-disclaimer {border-left: 4px solid #c2410c; padding: 8px 12px; background: rgba(194, 65, 12, 0.10);
                border-radius: 6px; color: var(--body-text-color);}
.hc-note {margin: 8px 2px 0; font-size: 0.92rem; color: var(--body-text-color);}
.hc-example-line p {margin: 4px 2px 0; font-weight: 600;}
.hc-sentences [role="gridcell"], .hc-sentences [role="gridcell"] *, .hc-sentences [role="columnheader"] *
    {font-family: var(--font) !important;}
/* break only between words: numbers and notes never split mid-word on a phone */
.hc-sentences [role="gridcell"], .hc-sentences [role="gridcell"] *, .hc-sentences [role="columnheader"] *
    {word-break: normal !important; overflow-wrap: normal !important; hyphens: none !important;}
.hc-example {white-space: normal !important; line-height: 1.3 !important; text-align: center;
              font-weight: 500 !important; font-size: 0.95rem !important;}
/* sentence-level checkbox: a darker box and text in light mode, a lighter box in dark mode */
.hc-explain {border: 1px solid var(--border-color-primary); border-radius: 8px;}
.hc-explain input[type="checkbox"] {border: 2px solid #374151 !important; width: 18px; height: 18px;}
.hc-explain label span, .hc-explain .info-text {color: var(--body-text-color) !important; opacity: 1;}
.dark .hc-explain input[type="checkbox"] {border-color: #d1d5db !important;}
@media (max-width: 768px) { .hc-verdict .hc-title {font-size: 1.1rem;} }
"""


# ---- model source (plumbing, unchanged) ---------------------------------------------------------

def resolve_model_source(run_dir: str | None, checkpoint: str | None, hub_repo: str | None) -> dict:
    """CLI argument > environment variable > default. A local run folder wins over a Hub repo."""
    run_dir = run_dir or os.environ.get("HD_RUN_DIR")
    checkpoint = checkpoint or os.environ.get("HD_CHECKPOINT")
    hub_repo = hub_repo or os.environ.get("HD_HUB_REPO")
    if run_dir:
        return {"kind": "local", "run_dir": run_dir, "checkpoint": checkpoint}
    if hub_repo:
        return {"kind": "hub", "repo": hub_repo}
    return {"kind": "local", "run_dir": APP_DEFAULT_RUN_DIR, "checkpoint": checkpoint}


def fetch_hub_run(repo: str, revision: str | None = None) -> str:
    """Download the run's files from a Hub model repo into one folder; returns that folder (the run_dir)."""
    from huggingface_hub import hf_hub_download
    paths = [hf_hub_download(repo, f, revision=revision) for f in HUB_FILES]
    for f in HUB_OPTIONAL_FILES:
        try:
            hf_hub_download(repo, f, revision=revision)
        except Exception:                                      # optional: About then omits the selection score
            pass
    return os.path.dirname(paths[0])


def cached_loader(load: Callable[[], object]) -> Callable[[], object]:
    """Call `load` once (thread-safe), then return the same object."""
    lock, box = threading.Lock(), {}

    def get():
        with lock:
            if "v" not in box:
                box["v"] = load()
        return box["v"]
    return get


def require_served_experiment(snapshot: dict) -> None:
    if snapshot.get("experiment") != SERVED_EXPERIMENT:
        raise ValueError(f"this app serves {SERVED_EXPERIMENT} runs only; the run is "
                         f"{snapshot.get('experiment')!r}")


# ---- /score API (unchanged) ---------------------------------------------------------------------

def make_predict(detector, get_nli: Callable[[], object] | None, score_fn=score):
    """The /score handler: (question, context, response, use_nli) -> (probability, label text, details dict)."""

    def predict(question: str, context: str, response: str, use_nli: bool = False):
        if use_nli and get_nli is None:
            raise gr.Error("NLI is disabled on this server.")
        try:
            nli = get_nli() if use_nli else None
            out = score_fn(question or "", context or "", response or "", detector, nli=nli)
        except ValueError as e:                       # e.g. empty context or response (fit_first refuses it)
            raise gr.Error(f"Cannot score this input: {e}") from e
        return out["prob"], LABEL_TEXT[out["label"]], out

    return predict


# ---- run info (read from files) -----------------------------------------------------------------

@dataclass
class RunInfo:
    threshold: float
    tuned_on: list[str]
    val_pr_auc: float | None     # best epoch's selection PR-AUC (val_history.json), if present
    results: dict | None         # results/rq2/<run>.json, if present
    results_path: str | None


def default_results_path(run_dir: str) -> str:
    return os.path.join("results", "rq2", os.path.basename(os.path.normpath(run_dir)) + ".json")


def read_run_info(run_dir: str, results_path: str | None, snapshot: dict | None = None) -> RunInfo:
    with open(os.path.join(run_dir, "metrics.json")) as f:
        metrics = json.load(f)
    val_pr_auc = None
    vh = os.path.join(run_dir, "val_history.json")
    if os.path.exists(vh):
        with open(vh) as f:
            val_pr_auc = max(float(e["pr_auc"]) for e in json.load(f))
    results = None
    if results_path and os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        if snapshot is not None:
            for k in ("experiment", "seed"):
                if results.get(k) != snapshot.get(k):
                    raise ValueError(f"{results_path}: {k} {results.get(k)!r} does not match the served run's "
                                     f"{snapshot.get(k)!r}")
    return RunInfo(threshold=float(metrics["threshold"]), tuned_on=list(metrics.get("threshold_tuned_on") or []),
                   val_pr_auc=val_pr_auc, results=results, results_path=results_path if results else None)


def source_list(sources: list[str]) -> str:
    return " + ".join(SOURCE_NAMES.get(s, s) for s in sources)


# ---- result column (UI text: a score, not a probability) ----------------------------------------

def fmt_score(prob: float, threshold: float) -> str:
    """Two decimals, or more when fewer would put the shown value on the wrong side of the threshold
    (0.0999 is shown as 0.0999, not 0.10, so the number agrees with "Not flagged")."""
    for d in range(2, 7):
        if (round(prob, d) >= threshold) == (prob >= threshold):
            return f"{prob:.{d}f}"
    return f"{prob:.6f}"


def verdict_html(prob: float, threshold: float) -> str:
    if prob >= threshold:
        cls, icon, title, sub = "hc-flag", "&#9888;", "Flagged: likely hallucinated", \
            "The response appears to contain content the context does not back up."
    else:
        cls, icon, title, sub = "hc-ok", "&#10003;", "Not flagged", \
            "The score is below the threshold. This does not prove the response is correct."
    return (f'<div class="hc-verdict {cls}" role="status"><span class="hc-icon" aria-hidden="true">{icon}</span>'
            f'<div><div class="hc-title">{title}</div><div class="hc-sub">{sub}</div></div></div>')


THRESHOLD_NOTE = ("The threshold is set low to catch more hallucinations, so some faithful answers are "
                  "flagged too.")


def result_verdict_html(prob: float, threshold: float) -> str:
    """The verdict card plus the one-sentence note on what the low threshold means."""
    return verdict_html(prob, threshold) + f'<p class="hc-note">{THRESHOLD_NOTE}</p>'


def empty_verdict_html() -> str:
    return ('<div class="hc-verdict hc-empty" role="status"><span class="hc-icon" aria-hidden="true">&#8230;</span>'
            '<div><div class="hc-title">No result yet</div>'
            '<div class="hc-sub">Fill in the three fields, or load an example, then press "Check response".</div>'
            '</div></div>')


def score_bar_html(prob: float, threshold: float) -> str:
    pct, tpct = max(0.0, min(1.0, prob)) * 100, max(0.0, min(1.0, threshold)) * 100
    fill = "hc-flag-fill" if prob >= threshold else "hc-ok-fill"
    shown = fmt_score(prob, threshold)
    return (f'<div aria-label="Hallucination score {shown}, threshold {threshold:.2f}">'
            f'<div class="hc-bar-label"><span>Hallucination score</span><strong>{shown}</strong></div>'
            f'<div class="hc-track"><div class="hc-fill {fill}" style="width:{pct:.1f}%"></div>'
            f'<div class="hc-marker" style="left:calc({tpct:.1f}% - 1px)" title="threshold {threshold:.2f}"></div>'
            f'</div><div class="hc-scale"><span style="left:0">0</span>'
            f'<span style="left:{tpct:.1f}%;transform:translateX(-0.45em)">&#9650; threshold {threshold:.2f}</span>'
            f'<span style="right:0">1</span></div>'
            f'</div>')


def score_sentence(prob: float, info: RunInfo) -> str:
    where = f"pooled {source_list(info.tuned_on)}" if len(info.tuned_on) > 1 else source_list(info.tuned_on)
    return (f"Hallucination score {fmt_score(prob, info.threshold)}. Responses scoring {info.threshold:.2f} or above are flagged "
            f"(threshold tuned on {where} validation data).")


def input_token_count(collator, question: str, context: str, response: str) -> int:
    """Untruncated length of the detector's input (same tokenizer, INPUT_FORMAT and special tokens)."""
    tok = collator.tokenizer
    first = tok(INPUT_FORMAT.format(query=question, context=context), add_special_tokens=False)["input_ids"]
    resp = tok(response, add_special_tokens=False)["input_ids"]
    return len(first) + len(resp) + tok.num_special_tokens_to_add(pair=True)


def trim_note(n_tokens: int, max_length: int) -> str:
    if n_tokens <= max_length:
        return ""
    return (f"Note: this input is {n_tokens:,} tokens; the model reads at most {max_length:,}, so it was trimmed "
            f"(the end of the context is cut first; the question is kept and the response keeps at least its "
            f"first 384 tokens). Content past the cut was not checked.")


def check_inputs(question: str, context: str, response: str) -> None:
    missing = [name for name, v in (("question", question), ("context", context), ("response", response))
               if not (v or "").strip()]
    if missing:
        hints = {"question": "the question that was asked", "context": "the retrieved context (the source passages)",
                 "response": "the response you want to check"}
        raise gr.Error("Please fill in " + "; ".join(f"the {m} field ({hints[m]})" for m in missing) + ".",
                       title="Missing input")


# ---- sentence-level explanation -----------------------------------------------------------------

def nli_note() -> str:
    return ("This sentence-level check uses a separate sentence-checking model (NLI), not the checker above. "
            "Support is how strongly the context backs each sentence (0 to 1); the weakest sentence is "
            "highlighted. It can disagree with the main verdict, and it is slow on a CPU.")


def sentence_rows(explained: dict) -> list[list]:
    rows = []
    for i, s in enumerate(explained["sentences"]):
        weak = i == explained["weakest_index"]
        low = (1.0 - s["support"]) >= explained["threshold"]
        note = "; ".join(x for x in ["weakest" if weak else "", "low support" if low else ""] if x)
        rows.append([i + 1, round(s["support"], 3), note, s["text"]])
    return rows


SENTENCE_HEADERS = ["#", "Support (0-1)", "Note", "Sentence"]   # numbers first: visible on a phone
WEAKEST_BG = "rgba(194, 65, 12, 0.22)"     # same orange as "flagged"; translucent so it reads in light and dark


def sentence_table(rows: list[list], weakest_index: int | None):
    """The rows as a pandas Styler with the weakest sentence's row highlighted (Gradio renders the styles)."""
    import pandas as pd
    df = pd.DataFrame(rows, columns=SENTENCE_HEADERS)
    hl = f"background-color: {WEAKEST_BG}; font-weight: 600"

    def style_row(row):
        return [hl if row.name == weakest_index else "" for _ in row]
    return df.style.apply(style_row, axis=1).format({"Support (0-1)": "{:.3f}"})


def make_check(detector, info: RunInfo, get_nli: Callable[[], object] | None, score_fn=score,
               explain_fn=explain_nli) -> Callable[..., dict]:
    """UI handler: validates, scores once with score_fn, optionally explains with NLI; returns the UI values."""

    def check(question: str, context: str, response: str, explain: bool = False) -> dict:
        check_inputs(question, context, response)
        if explain and get_nli is None:
            raise gr.Error("The sentence-level check is disabled on this server.")
        try:
            n_tokens = input_token_count(detector.collator, question, context, response)
            t0 = time.perf_counter()
            out = score_fn(question, context, response, detector)
            ms = (time.perf_counter() - t0) * 1000
        except ValueError as e:
            raise gr.Error(f"Cannot check this input: {e}") from e
        prob = float(out["prob"])
        res = {"prob": prob, "verdict": result_verdict_html(prob, info.threshold), "bar": score_bar_html(prob, info.threshold),
               "sentence": score_sentence(prob, info), "timing": f"Checked in {ms:.0f} ms.",
               "trim_note": trim_note(n_tokens, detector.collator.max_length), "sentences": [], "nli_note": ""}
        res["weakest_index"] = None
        if explain:
            t1 = time.perf_counter()
            ex = explain_fn(question, context, response, get_nli())
            res["weakest_index"] = ex["weakest_index"]
            nms = (time.perf_counter() - t1) * 1000
            res["sentences"] = sentence_rows(ex)
            verdict = "flags" if ex["label"] == 1 else "does not flag"
            res["nli_note"] = (f"{nli_note()}\n\nThe NLI baseline {verdict} this response (its score "
                               f"{ex['prob']:.2f}, threshold {ex['threshold']:.2f}; weakest sentence #"
                               f"{ex['weakest_index'] + 1}). Took {nms:.0f} ms.")
        return res

    return check


# ---- examples -----------------------------------------------------------------------------------

def load_examples(path: str = EXAMPLES_PATH) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)["examples"]


LABEL_NAMES = {0: "faithful", 1: "hallucinated"}


def example_kind(label: int, prob: float, threshold: float) -> str:
    """What the example shows, from its RAGBench label and the run's saved score."""
    flagged = prob >= threshold
    if label == 1:
        return "Hallucinated answer, correctly flagged" if flagged else "Hallucinated answer, missed"
    return "Faithful answer, flagged by mistake" if flagged else "Faithful answer, correctly cleared"


def example_label(i: int, ex: dict, threshold: float) -> str:
    return f"{i + 1} · {example_kind(int(ex['label']), float(ex['prob']), threshold)}"


def example_line(label: int, prob: float, threshold: float) -> str:
    agrees = (prob >= threshold) == (label == 1)
    return f"RAGBench label: {LABEL_NAMES[label]}. The checker {'agrees' if agrees else 'disagrees'}."


def forget_if_edited(examples: list[dict], question: str, context: str, response: str,
                     example_idx: int | None):
    """On any field change: keep the loaded example only while the fields still hold its exact text.

    Loading an example changes the fields too, but to the example's own text, so it is kept; any edit drops it
    and clears its label line. Returns (example index or None, label line update).
    """
    if example_idx is not None and (question, context, response) == example_fields(examples, example_idx):
        return example_idx, gr.update()
    return None, ""


def example_fields(examples: list[dict], i: int) -> tuple[str, str, str]:
    e = examples[i]
    return e["question"], e["context"], e["response"]


# ---- About and API text -------------------------------------------------------------------------

def _fmt_metrics_row(name: str, m: dict) -> str:
    return (f"| {name} | {m['pr_auc']:.3f} (prevalence {m['prevalence']:.2f}) | {m['roc_auc']:.3f} | "
            f"{m['f1']:.3f} | {m['n']:,} ({m['n_pos']:,}) |")


# training file -> (group, sources it holds); the plain-language training sentence is built from the snapshot
TRAIN_FILE_SOURCES = {
    "data/unified_v2/train.jsonl": ("general", ["ragtruth", "halueval"]),
    "data/clinical/train.jsonl.gz": ("clinical", ["ragbench_pubmedqa", "ragbench_covidqa", "medhallu"]),
}


def _and_list(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def training_sentence(train_paths: list[str]) -> str:
    """e.g. "Trained on RAGTruth and HaluEval (general) plus PubMedQA, CovidQA and MedHallu (clinical)"."""
    parts = []
    for p in train_paths:
        if p not in TRAIN_FILE_SOURCES:
            raise ValueError(f"unknown training file {p!r}: add it to TRAIN_FILE_SOURCES")
        group, sources = TRAIN_FILE_SOURCES[p]
        parts.append(f"{_and_list([SOURCE_NAMES[x] for x in sources])} ({group})")
    return "Trained on " + " plus ".join(parts)


def technical_markdown(detector, info: RunInfo) -> str:
    snap = detector.snapshot
    train = snap["config"]["data"]["train_path"]
    train = train if isinstance(train, list) else [train]
    lines = [f"- Run `{detector.model_id}`, git `{snap.get('git_sha')}`.",
             f"- Training files: {', '.join(f'`{p}`' for p in train)}.",
             "- Threshold and tuned-on sources: the run's `metrics.json`; selection PR-AUC: its `val_history.json`."]
    if info.results_path:
        lines.append(f"- Test results: `{info.results_path}`.")
    lines.append(f"- Sentence-level check: the Phase 6 zero-shot NLI baseline `{NLI_MODEL_ID}`.")
    return "\n".join(lines + ["", describe_model(detector)])


def about_markdown(detector, info: RunInfo) -> str:
    snap = detector.snapshot
    cfg = snap["config"]
    who = f"{snap['experiment']}, seed {snap.get('seed')}, single run"
    train = cfg["data"]["train_path"]
    train = train if isinstance(train, list) else [train]
    backbone = cfg["model"]["name"].split("/")[-1]
    where = f"pooled {source_list(info.tuned_on)}" if len(info.tuned_on) > 1 else source_list(info.tuned_on)
    lines = [
        "### Model",
        f"- A fine-tuned {backbone} classifier that reads the question, context and response together "
        f"(experiment {snap['experiment']}, seed {snap.get('seed')}).",
        f"- {training_sentence(train)}.",
        f"- Flags responses scoring **{info.threshold:.2f}** or above; the threshold was tuned on {where} "
        f"validation data.",
    ]
    if info.val_pr_auc is not None:
        lines.append(f"- This seed was chosen among the G+C seeds for the best clinical validation PR-AUC "
                     f"({info.val_pr_auc:.4f}).")
    lines += ["", f"### Test results: this checkpoint ({who})", ""]
    if info.results:
        lines += ["| Test set (clean) | PR-AUC | AUROC | F1 at threshold | rows (hallucinated) |",
                  "|---|---|---|---|---|"]
        for s in CLINICAL_TEST:
            if s in info.results.get("test", {}):
                lines.append(_fmt_metrics_row(SOURCE_NAMES[s], info.results["test"][s]))
        if "ragtruth" in info.results.get("general", {}):
            lines.append(_fmt_metrics_row("RAGTruth (general)", info.results["general"]["ragtruth"]))
        lines += ["", "PR-AUC is the main measure; compare it with the prevalence (the PR-AUC of random guessing)."]
    else:
        lines.append("_Test results file not found on this server._")
    lines += ["", "Reported results are mean ± SD over 3 seeds: see results/rq2.md.", "", "### Limitations"]
    cov = (info.results or {}).get("test", {}).get("ragbench_covidqa")
    cov_txt = f" ({cov['n']} clean test rows, {cov['n_pos']} hallucinated)" if cov else ""
    lines += [
        "- MedHallu's training and test hallucinations come from the same generation pipeline, so trained models "
        "may learn the generator's style (C and G+C score about 0.99 at every difficulty level).",
        "- MedHallu's faithful answers are abstract conclusions not present in the context, so a strict "
        "faithfulness check can reject them.",
        f"- CovidQA is small{cov_txt}: its numbers are uncertain.",
        "- Labels are partly LLM-annotated (RAGBench), so some reference labels may themselves be wrong.",
        "- Inputs longer than 1,024 tokens are trimmed; text past the cut is not checked.",
        "", "<details><summary>Technical details</summary>", "",
        technical_markdown(detector, info), "", "</details>",
    ]
    return "\n".join(lines)


WHATS_NEXT = [
    "Span-level highlighting: marking the exact unsupported words, not only a score for the whole response.",
    "Longer inputs: splitting long contexts into parts instead of trimming them at 1,024 tokens.",
    "Calibrated probabilities: turning the raw score into a probability that matches observed error rates.",
    "Pipeline monitoring: running the checker as a step inside a RAG pipeline to flag answers as they are produced.",
    "Batch scoring: checking many responses at once from a CSV file.",
    "Human-labelled evaluation: testing on clinical data labelled by people, including clinical notes.",
]


def whats_next_markdown() -> str:
    return ("Possible future work, not built in this prototype.\n\n"
            + "\n".join(f"- {x}" for x in WHATS_NEXT))


def api_markdown(info: RunInfo) -> str:
    return f"""### Call the checker from Python

The `/score` endpoint is stable: same inputs and outputs as earlier versions of this demo.

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860/")      # or the Space URL
prob, label, details = client.predict(
    "What is the first-line treatment for type 2 diabetes?",          # question
    "Metformin is recommended as first-line therapy for most adults.",  # retrieved context
    "Insulin is the first-line treatment.",                           # response to check
    False,                                                            # use_nli: also run the NLI baseline
    api_name="/score",
)
```

**Inputs**

| name | type | meaning |
|---|---|---|
| `question` | str | the user's question |
| `context` | str | the retrieved context (required, non-empty) |
| `response` | str | the response to check (required, non-empty) |
| `use_nli` | bool, default `False` | also score with the NLI baseline (slow; first call loads it) |

**Outputs** (a tuple of three)

| name | type | meaning |
|---|---|---|
| `prob` | float | hallucination score between 0 and 1 (higher = more likely hallucinated; not a calibrated probability) |
| `label` | str | `"{LABEL_TEXT[1]}"` if `prob >= {info.threshold:.2f}`, else `"{LABEL_TEXT[0]}"` |
| `details` | dict | `prob`, `label` (1 = flagged), `threshold`, `model_id`; plus `nli` (`prob`, `label`, `threshold`, `model_id`, `n_pairs`) when `use_nli` is true |

Errors (empty context or response, NLI disabled) come back as a Gradio error with a message.
"""


# ---- layout -------------------------------------------------------------------------------------

def header_markdown() -> str:
    return (f"# {PRODUCT_NAME}\n"
            "Checks whether an answer from a retrieval-augmented (RAG) system says things its retrieved context "
            "does not support.")


UI_OUTPUT_NAMES = ["verdict", "example_line", "bar", "sentence", "timing", "trim_note", "nli_note", "table"]


def make_ui_check(check: Callable[..., dict], info: RunInfo, examples: list[dict]) -> Callable:
    """Gradio handler: check() plus the example's label line; returns values in UI_OUTPUT_NAMES order."""

    def ui_check(q, c, r, explain, example_idx):
        res = check(q, c, r, explain)
        line = ""
        if example_idx is not None:
            line = example_line(int(examples[example_idx]["label"]), res["prob"], info.threshold)
        table = (gr.update(value=sentence_table(res["sentences"], res["weakest_index"]), visible=True)
                 if res["sentences"] else gr.update(value=None, visible=False))
        return (res["verdict"], line, res["bar"], res["sentence"], res["timing"], res["trim_note"],
                res["nli_note"], table)

    return ui_check


def build_demo(detector, info: RunInfo, get_nli: Callable[[], object] | None, score_fn=score,
               explain_fn=explain_nli, examples: list[dict] | None = None) -> gr.Blocks:
    predict = make_predict(detector, get_nli, score_fn)
    check = make_check(detector, info, get_nli, score_fn, explain_fn)
    examples = examples if examples is not None else load_examples()

    with gr.Blocks(title=PRODUCT_NAME) as demo:
        gr.Markdown(header_markdown())
        gr.HTML(f'<div class="hc-disclaimer" role="note"><strong>{html.escape(DISCLAIMER)}</strong></div>')

        with gr.Tabs():
            with gr.Tab("Check a response"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=320):
                        ex_btns = []
                        if examples:
                            gr.Markdown("**Try an example** (clean PubMedQA test rows from RAGBench; "
                                        "labels are RAGBench's)")
                            for start in range(0, len(examples), 2):
                                with gr.Row(equal_height=True):
                                    for i in range(start, min(start + 2, len(examples))):
                                        ex_btns.append(gr.Button(example_label(i, examples[i], info.threshold),
                                                                 variant="secondary", min_width=140,
                                                                 elem_classes="hc-example"))
                        question = gr.Textbox(label="Question", lines=2, max_lines=4,
                                              info="What the user asked.",
                                              placeholder="e.g. Does drug X reduce mortality in sepsis?")
                        context = gr.Textbox(label="Retrieved context", lines=8, max_lines=16,
                                             info="The passages the RAG system retrieved and gave the model.",
                                             placeholder="Paste the retrieved passages here.")
                        response = gr.Textbox(label="Response", lines=4, max_lines=10,
                                              info="The generated answer you want to check.",
                                              placeholder="Paste the answer to check here.")
                        explain = gr.Checkbox(label="Explain with sentence-level check",
                                              info="Runs a separate NLI model on each sentence (slower).",
                                              value=False, visible=get_nli is not None,
                                              elem_classes="hc-explain")
                        with gr.Row():
                            run_btn = gr.Button("Check response", variant="primary")
                            clear_btn = gr.Button("Clear", variant="secondary")

                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("### Result")
                        verdict = gr.HTML(empty_verdict_html())
                        ex_line = gr.Markdown("", elem_classes="hc-example-line")
                        bar = gr.HTML("")
                        sentence = gr.Markdown("")
                        timing = gr.Markdown("")
                        trimmed = gr.Markdown("")
                        nli_md = gr.Markdown("")
                        table = gr.Dataframe(headers=SENTENCE_HEADERS, value=None, label="Sentence-level check",
                                             interactive=False, wrap=True, visible=False,
                                             elem_classes="hc-sentences", max_height=900,
                                             column_widths=["44px", "84px", "96px", "300px"])

                with gr.Accordion("About this model", open=False):
                    gr.Markdown(about_markdown(detector, info))
                with gr.Accordion("What's next (planned, not built)", open=False):
                    gr.Markdown(whats_next_markdown())

            with gr.Tab("Use the API"):
                gr.Markdown(api_markdown(info))

        # /score: the Phase 7 endpoint, kept on hidden components with the original types and labels
        with gr.Column(visible=False):
            a_q = gr.Textbox(label="Question")
            a_c = gr.Textbox(label="Retrieved context")
            a_r = gr.Textbox(label="Response to check")
            a_nli = gr.Checkbox(label="Also score with the NLI baseline (slow on CPU; first use loads it)", value=False)
            a_btn = gr.Button("Score")
            a_prob = gr.Number(label="P(hallucinated)", precision=4)
            a_label = gr.Textbox(label="Label at the run's validation threshold")
            a_details = gr.JSON(label="Details")
        a_btn.click(predict, inputs=[a_q, a_c, a_r, a_nli], outputs=[a_prob, a_label, a_details], api_name="score")

        ex_state = gr.State(None)                 # index of the loaded example, None once an input is edited
        outputs = [verdict, ex_line, bar, sentence, timing, trimmed, nli_md, table]   # UI_OUTPUT_NAMES order
        ui_check = make_ui_check(check, info, examples)
        inputs = [question, context, response, explain, ex_state]

        def ui_clear():
            return ("", "", "", False, None, empty_verdict_html(), "", "", "", "", "", "",
                    gr.update(value=None, visible=False))

        run_btn.click(ui_check, inputs=inputs, outputs=outputs, api_visibility="private")
        clear_btn.click(ui_clear, inputs=None, outputs=[question, context, response, explain, ex_state] + outputs,
                        api_visibility="private")
        for box in (question, context, response):
            box.change(lambda q, c, r, i: forget_if_edited(examples, q, c, r, i),
                       inputs=[question, context, response, ex_state], outputs=[ex_state, ex_line],
                       api_visibility="private", show_progress="hidden")
        for i, b in enumerate(ex_btns):
            b.click(lambda i=i: (*example_fields(examples, i), i), inputs=None,
                    outputs=[question, context, response, ex_state], api_visibility="private").then(
                ui_check, inputs=inputs, outputs=outputs, api_visibility="private")
    return demo


def api_names(demo: gr.Blocks) -> list[str]:
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    return [f.api_name for f in fns if getattr(f, "api_name", None)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--hub-repo", default=None)
    ap.add_argument("--results-json", default=os.environ.get("HD_RESULTS_JSON"),
                    help="test results shown under About (default results/rq2/<run>.json)")
    ap.add_argument("--device", default=None, help="default: cuda > mps > cpu")
    ap.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    src = resolve_model_source(args.run_dir, args.checkpoint, args.hub_repo)
    t0 = time.perf_counter()
    if src["kind"] == "hub":
        run_dir, checkpoint = fetch_hub_run(src["repo"]), None
    else:
        run_dir, checkpoint = src["run_dir"], src["checkpoint"]
    with open(os.path.join(run_dir, "config_snapshot.json")) as f:
        require_served_experiment(json.load(f))           # before reading 600 MB of weights
    detector = load_detector(run_dir, checkpoint=checkpoint, device=args.device)
    print(f"loaded {detector.model_id} ({detector.snapshot['experiment']}) on {detector.device} "
          f"in {time.perf_counter() - t0:.1f}s (start-up, includes any download)", flush=True)
    info = read_run_info(run_dir, args.results_json or default_results_path(run_dir), snapshot=detector.snapshot)

    get_nli = None
    if os.environ.get("HD_DISABLE_NLI") != "1":
        get_nli = cached_loader(lambda: load_nli(device=detector.device))
    demo = build_demo(detector, info, get_nli)
    demo.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port,
                                                   theme=gr.themes.Soft(), css=CSS)


if __name__ == "__main__":
    main()
