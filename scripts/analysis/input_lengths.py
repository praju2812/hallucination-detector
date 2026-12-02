"""Per-row encoded input length for every split of the general and clinical data (read-only on the data).

Length per row = special tokens + "Question: {query} Context: {context}" + response, tokenised with the ModernBERT
tokenizer exactly as the training encoder (src/encoding.py) counts it, with NO truncation (common.full_lengths,
self-checked against Collator.encode_with_response_budget on sampled rows of every file).

Files: general train / val / test (data/unified_v2) and clinical train / val / test (clean) / test_full (data/clinical).

Run: python -m scripts.analysis.input_lengths [--out-dir results/analysis_2026-12-02]
Writes: <out-dir>/input_lengths.jsonl.gz  one line per row: dataset, split (file name), idx (row position in the
                                          file), source, task, total, first, query, response
        <out-dir>/input_lengths.md        per dataset, split and source: n, mean + 2 SD, p95, % of rows over the
                                          1,024-token window; provenance (tokenizer revision, data sha1s, git)
Summary statistics use scripts.analysis.a_lengths.describe (sample SD, n - 1; p95 by linear interpolation).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

from scripts.analysis.a_lengths import describe
from scripts.analysis.common import (check_out_dir, full_lengths, load_config, load_tokenizer, md_table,
                                     self_check_lengths)
from src.train import git_state
from utils.io import read_jsonl, write_jsonl

WINDOW = 1024
DEFAULT_OUT_DIR = "results/analysis_2026-12-02"
FILES = {  # (dataset, split) -> file; clinical "test" is the clean test set
    ("general", "train"): "data/unified_v2/train.jsonl",
    ("general", "val"): "data/unified_v2/val.jsonl",
    ("general", "test"): "data/unified_v2/test.jsonl",
    ("clinical", "train"): "data/clinical/train.jsonl.gz",
    ("clinical", "val"): "data/clinical/val.jsonl",
    ("clinical", "test"): "data/clinical/test.jsonl",
    ("clinical", "test_full"): "data/clinical/test_full.jsonl",
}
ALL = "all sources"


def row_records(tok, rows: list[dict], dataset: str, split: str) -> list[dict]:
    """One length record per row, in file order (idx = row position, as in predictions.jsonl)."""
    L = full_lengths(tok, rows)
    return [{"dataset": dataset, "split": split, "idx": i, "source": r["source"], "task": r.get("task"),
             "total": int(L["total"][i]), "first": int(L["first"][i]), "query": int(L["query"][i]),
             "response": int(L["response"][i])} for i, r in enumerate(rows)]


def summarize(recs: list[dict], window: int = WINDOW) -> list[dict]:
    """Per (dataset, split, source) and per (dataset, split) over all sources: n, mean + 2 SD, p95, % over window."""
    groups: dict[tuple, list[int]] = {}
    for r in recs:
        for src in (r["source"], ALL):
            groups.setdefault((r["dataset"], r["split"], src), []).append(r["total"])
    out = []
    for (dataset, split, src), totals in groups.items():
        L = np.array(totals)
        d = describe(L) if len(L) > 1 else {"mean_2sd": float("nan"), "p95": float(L[0])}
        out.append({"dataset": dataset, "split": split, "source": src, "n": int(len(L)),
                    "mean_2sd": float(d["mean_2sd"]), "p95": float(d["p95"]),
                    "pct_over_window": float((L > window).mean() * 100)})
    order = {k: i for i, k in enumerate(FILES)}
    return sorted(out, key=lambda r: (order.get((r["dataset"], r["split"]), 99), r["source"] == ALL, r["source"]))


def format_markdown(table: list[dict], meta: dict, window: int = WINDOW) -> str:
    lines = ["# Encoded input length per split and source", "",
             f"Untruncated encoded length (tokens) as the training encoder counts it; window = {window:,} tokens. "
             "Clinical `test` is the clean test set; `test_full` is the full official test set. "
             "mean + 2 SD uses the sample SD (n - 1); p95 uses linear interpolation.", "",
             md_table(["dataset", "split", "source", "n", "mean + 2 SD", "p95", f"% over {window:,}"],
                      [[r["dataset"], r["split"], r["source"], r["n"], f"{r['mean_2sd']:.1f}", f"{r['p95']:.1f}",
                        f"{r['pct_over_window']:.2f}"] for r in table]),
             "", "## Provenance", ""]
    lines += [f"- {k}: {v}" for k, v in meta.items()]
    return "\n".join(lines) + "\n"


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_revision(name: str) -> str | None:
    """Snapshot (commit) of the cached tokenizer files, read from the Hugging Face cache path."""
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(name, "tokenizer.json")
        return Path(p).parent.name if isinstance(p, str) else None
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    git = git_state()  # read once, before writing anything
    out = check_out_dir(args.out_dir)

    cfg = load_config()
    tok = load_tokenizer(cfg)
    recs, checked = [], 0
    for (dataset, split), path in FILES.items():
        rows = read_jsonl(path)
        part = row_records(tok, rows, dataset, split)
        checked += self_check_lengths(tok, rows, np.array([r["total"] for r in part]))
        recs += part
        print(f"{dataset} {split}: {len(rows)} rows", file=sys.stderr)

    table = summarize(recs)
    meta = {"tokenizer": cfg["model"]["name"], "tokenizer_revision": tokenizer_revision(cfg["model"]["name"]),
            "n_special": tok.num_special_tokens_to_add(pair=True),
            "self_check_rows": f"{checked} (full length == Collator.encode_with_response_budget at an untruncating window)",
            **{f"sha1 {p}": _sha1(p) for p in FILES.values()},
            "git_sha": git["git_sha"], "git_dirty": git["git_dirty"],
            "command": "python -m scripts.analysis.input_lengths " + " ".join(argv if argv is not None else sys.argv[1:])}
    write_jsonl(recs, str(out / "input_lengths.jsonl.gz"))
    with open(out / "input_lengths.md", "w", encoding="utf-8") as f:
        f.write(format_markdown(table, meta))
    print(f"wrote {out / 'input_lengths.jsonl.gz'} ({len(recs)} rows) and {out / 'input_lengths.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
