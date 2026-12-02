"""Per-row encoded input lengths (scripts/analysis/input_lengths.py, plumbing).

Toy rows with a whitespace tokenizer check the row records, the summary table and the markdown. The committed file
is checked against the data files (row counts) and against the earlier general-train summary in
results/analysis_2026-11-21_G-fit-first/a_lengths.json (mean + 2 SD and p95 of all general train rows).

Run: python -m pytest tests/test_input_lengths.py
"""

import json
import os

import numpy as np
import pytest

from scripts.analysis import input_lengths as il
from utils.io import read_jsonl


class WhitespaceTok:
    """Stand-in tokenizer: one token per whitespace-separated word, 3 special tokens for a pair."""
    def num_special_tokens_to_add(self, pair=True):
        return 3

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [t.split() for t in texts]}


def _row(source, task, q, c, a):
    return {"source": source, "task": task, "query": q, "context": c, "answer": a, "label": 0, "group_id": "g"}


def test_row_records_count_tokens_like_the_encoder():
    rows = [_row("ragtruth", "qa", "what is x", "x is y", "y"), _row("halueval", "qa", "q", "a b c d", "e f")]
    recs = il.row_records(WhitespaceTok(), rows, dataset="general", split="train")
    # first segment = "Question: {q} Context: {c}" -> 4 fixed words + query + context
    assert recs[0] == {"dataset": "general", "split": "train", "idx": 0, "source": "ragtruth", "task": "qa",
                       "total": 3 + (2 + 3 + 3) + 1, "first": 2 + 3 + 3, "query": 2 + 3, "response": 1}
    assert recs[1]["idx"] == 1 and recs[1]["total"] == 3 + (2 + 1 + 4) + 2


def test_summary_per_source_and_all_sources():
    lens = [100, 200, 300, 400, 2000]
    recs = [{"dataset": "general", "split": "train", "idx": i, "source": "ragtruth" if i < 3 else "halueval",
             "task": "qa", "total": t} for i, t in enumerate(lens)]
    table = {(r["dataset"], r["split"], r["source"]): r for r in il.summarize(recs)}
    allr = table[("general", "train", "all sources")]
    L = np.array(lens, dtype=float)
    assert allr["n"] == 5
    assert allr["mean_2sd"] == pytest.approx(L.mean() + 2 * L.std(ddof=1))
    assert allr["p95"] == pytest.approx(np.percentile(L, 95))
    assert allr["pct_over_window"] == pytest.approx(20.0)  # one of five rows above 1,024
    assert table[("general", "train", "ragtruth")]["n"] == 3
    assert table[("general", "train", "halueval")]["pct_over_window"] == pytest.approx(50.0)


def test_markdown_has_one_row_per_group():
    recs = [{"dataset": "clinical", "split": "test_full", "idx": 0, "source": "medhallu", "task": "qa", "total": 50}]
    md = il.format_markdown(il.summarize(recs), {"tokenizer": "t", "git_sha": "abc", "git_dirty": False})
    assert "| clinical | test_full | medhallu | 1 |" in md
    assert "| clinical | test_full | all sources | 1 |" in md
    assert "1,024" in md


COMMITTED = "results/analysis_2026-12-02/input_lengths.jsonl.gz"
A_LENGTHS = "results/analysis_2026-11-21_G-fit-first/a_lengths.json"


@pytest.mark.skipif(not os.path.exists(COMMITTED), reason="per-row lengths not generated yet")
def test_committed_file_matches_data_and_earlier_summary():
    recs = read_jsonl(COMMITTED)
    counts = {}
    for r in recs:
        counts[(r["dataset"], r["split"])] = counts.get((r["dataset"], r["split"]), 0) + 1
    for (dataset, split), path in il.FILES.items():
        assert counts[(dataset, split)] == len(read_jsonl(path)), (dataset, split)
    gen_train = np.array([r["total"] for r in recs if r["dataset"] == "general" and r["split"] == "train"])
    with open(A_LENGTHS) as f:
        ref = json.load(f)["scopes"]["train only"]["all sources"]["describe"]
    assert len(gen_train) == ref["n"]
    assert gen_train.mean() + 2 * gen_train.std(ddof=1) == pytest.approx(ref["mean_2sd"])
    assert np.percentile(gen_train, 95) == pytest.approx(ref["p95"])
