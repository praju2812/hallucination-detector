"""Pick the demo's four example rows from the clean clinical test set by a fixed rule; write app/examples.json.

Run from the repo root:
    python -m scripts.select_demo_examples
    python -m scripts.select_demo_examples --run-dir runs/run_seed44_20261126_011515 --out app/examples.json

Inputs: data/clinical/test.jsonl (clean), data/clinical/test_full.jsonl, and the served run's saved
predictions.jsonl (split test_full) and metrics.json (threshold). Clean-test scores are taken from the test_full
predictions with src.rq1.assign_row_keys + derive_clean_predictions, as RQ1/RQ2 do. No model is run.

Rule (fixed before looking at the rows; source and word limit are never relaxed):
    pool   = clean test rows with source ragbench_pubmedqa and a context under 250 words (whitespace split)
    rule 1 = faithful, correctly not flagged:      label 0, prob <  threshold, lower-median prob
    rule 2 = hallucinated, correctly flagged:      label 1, prob >= threshold, lower-median prob
    rule 3 = borderline:                           any label, |prob - threshold| >= 0.005, smallest gap
             (the margin keeps the pick clearly on one side, so another device's tiny score drift
             cannot flip its verdict)
    rule 4 = model miss:                           label 1, prob <  threshold, lower-median prob
    Rules run in order 1..4; each excludes rows already picked, so the four row_keys are distinct.
    Lower-median = element (n - 1) // 2 after sorting by (prob, row_key): always one real row.
    Ties (rule 3) are broken by row_key. A rule with no candidate stops the script (NoCandidateError).
Examples 1 and 2 are correct by construction; they do not represent accuracy. Example 4 is a failure.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable

from src.rq1 import assign_row_keys, derive_clean_predictions
from utils.io import read_jsonl

DEFAULT_RUN_DIR = "runs/run_seed44_20261126_011515"
SOURCE = "ragbench_pubmedqa"
MAX_CONTEXT_WORDS = 250
LABEL_TEXT = {0: "faithful", 1: "hallucinated"}
BORDERLINE_MARGIN = 0.005


class NoCandidateError(ValueError):
    """A rule found no row; the filters are not relaxed."""


def lower_median(rows: list[dict]) -> dict:
    ordered = sorted(rows, key=lambda r: (r["prob"], r["row_key"]))
    return ordered[(len(ordered) - 1) // 2]


def closest_to(rows: list[dict], threshold: float) -> dict:
    return min(rows, key=lambda r: (abs(r["prob"] - threshold), r["row_key"]))


def outside_margin(r: dict, threshold: float, margin: float = BORDERLINE_MARGIN) -> bool:
    return abs(r["prob"] - threshold) >= margin


def rules(threshold: float) -> list[tuple[int, str, Callable[[dict], bool], Callable[[list[dict]], dict]]]:
    """(number, text, candidate filter, picker), in the order they run."""
    return [
        (1, f"faithful (label 0), score < {threshold:g}: lower-median score",
         lambda r: r["label"] == 0 and r["prob"] < threshold, lower_median),
        (2, f"hallucinated (label 1), score >= {threshold:g}: lower-median score",
         lambda r: r["label"] == 1 and r["prob"] >= threshold, lower_median),
        (3, f"borderline: score closest to the threshold {threshold:g} with a gap of at least "
            f"{BORDERLINE_MARGIN:g} (any label)",
         lambda r: outside_margin(r, threshold), lambda rs: closest_to(rs, threshold)),
        (4, f"model miss: hallucinated (label 1), score < {threshold:g}: lower-median score",
         lambda r: r["label"] == 1 and r["prob"] < threshold, lower_median),
    ]


def in_pool(r: dict, source: str = SOURCE, max_words: int = MAX_CONTEXT_WORDS) -> bool:
    return r["source"] == source and len(r["context"].split()) < max_words


def pick_examples(rows: list[dict], threshold: float, source: str = SOURCE,
                  max_words: int = MAX_CONTEXT_WORDS) -> list[dict]:
    """rows: clean test rows with row_key and prob attached. Returns 4 picked rows (copies) with rule + rule_text."""
    pool = [r for r in rows if in_pool(r, source, max_words)]
    picked: list[dict] = []
    taken: set[str] = set()
    for num, text, keep, pick in rules(threshold):
        left = [r for r in pool if r["row_key"] not in taken]
        cands = [r for r in left if keep(r)]
        if not cands:
            raise NoCandidateError(
                f"rule {num} ({text}): 0 candidates among {len(left)} rows left in the pool "
                f"({source}, context < {max_words} words, {len(taken)} rows already picked); filters not relaxed")
        choice = dict(pick(cands), rule=num, rule_text=text, n_candidates=len(cands))
        picked.append(choice)
        taken.add(choice["row_key"])
    return picked


def attach_clean_probs(clean_rows: list[dict], full_rows: list[dict], preds: list[dict]) -> list[dict]:
    """Clean test rows (file order) with row_key and the run's saved prob, via the test_full predictions."""
    keys = assign_row_keys(full_rows)
    full_preds = []
    for p in preds:
        if p["split"] != "test_full":
            continue
        q = dict(p)
        q["row_key"] = keys[p["idx"]]
        full_preds.append(q)
    if len(full_preds) != len(full_rows):
        raise ValueError(f"{len(full_preds)} test_full predictions but {len(full_rows)} test_full rows")
    clean_preds = derive_clean_predictions(full_preds, clean_rows)
    return [dict(r, row_key=p["row_key"], prob=float(p["prob"])) for r, p in zip(clean_rows, clean_preds)]


def to_record(r: dict) -> dict:
    return {"rule": r["rule"], "rule_text": r["rule_text"], "n_candidates": r.get("n_candidates"),
            "row_key": r["row_key"], "source": r["source"], "group_id": r.get("group_id"),
            "label": int(r["label"]), "label_text": LABEL_TEXT[int(r["label"])], "prob": float(r["prob"]),
            "question": r["query"], "context": r["context"], "response": r["answer"]}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    ap.add_argument("--clinical-dir", default="data/clinical")
    ap.add_argument("--out", default="app/examples.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    with open(os.path.join(args.run_dir, "metrics.json")) as f:
        threshold = float(json.load(f)["threshold"])
    clean = read_jsonl(os.path.join(args.clinical_dir, "test.jsonl"))
    full = read_jsonl(os.path.join(args.clinical_dir, "test_full.jsonl"))
    preds = read_jsonl(os.path.join(args.run_dir, "predictions.jsonl"))
    rows = attach_clean_probs(clean, full, preds)
    picks = pick_examples(rows, threshold)
    out = {"run": os.path.basename(os.path.normpath(args.run_dir)), "threshold": threshold,
           "source": SOURCE, "max_context_words": MAX_CONTEXT_WORDS,
           "pool_size": sum(in_pool(r) for r in rows),
           "note": "Examples 1 and 2 are correct by construction and do not represent accuracy; example 4 is a "
                   "failure. Labels are RAGBench's (LLM-annotated). Rows from RAGBench (CC BY 4.0).",
           "examples": [to_record(p) for p in picks]}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")
    for p in picks:
        print(f"rule {p['rule']}: {p['row_key']}  label {p['label']}  prob {p['prob']:.4f}  "
              f"({p['n_candidates']} candidates)")
    print(f"wrote {args.out} (pool {out['pool_size']} rows, threshold {threshold:g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
