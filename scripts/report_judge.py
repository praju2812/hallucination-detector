"""Phase 8 (RQ3): judge vs G vs NLI on the same rows, MedHallu sanity check, judge latency and cost.

Run (after scripts/score_judge.py --pass main, determinism and paper):
    python -m scripts.report_judge
    python -m scripts.report_judge --price-per-hour <USD> --price-source "<what, where, date>"

Same rows (decision, 25 Nov): G (each RQ1 seed) and NLI are restricted to the judge subset (405 row keys) from their
existing per-row predictions; nothing is rescored. The report refuses unless every method covers exactly those keys
with the same label and group_id. Clinical rows are the CLEAN test rows (taken from test_full by row key, as in RQ1).
AUROC is the primary cross-method metric; PR-AUC is shown beside each stratum's prevalence. F1: judge from its
verdict; G and NLI at threshold (a) (tuned on RAGTruth validation, as in RQ1 / Phase 6).

Writes results/judge/<tag>/metrics.json, results/judge.md and results/latency/judge_<latency tag>.json.
Spec: tests/test_judge_plumbing.py (coverage, joins, latency shape); judge metric logic is src.judge.judge_metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from scripts.measure_latency import cost_per_1000, summarize_latency
from scripts.score_judge import OUT_ROOT, model_tag
from scripts.score_nli import compare_passes
from src.judge import JUDGE_MODEL, PAPER_F1_REF, PAPER_F1_SOURCE, judge_metrics
from src.metrics import thresholded_metrics
from src.rq1 import assign_row_keys, cluster_bootstrap_ci, derive_clean_predictions, spread, subset_metrics
from utils.io import read_jsonl

RQ1_ROOT = "results/rq1"
RUNS_ROOT = "../Hallucination_detector/runs"
NLI_DIR = "results/nli/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
GENERAL_TEST = "data/unified_v2/test.jsonl"
CLINICAL_TEST = "data/clinical/test.jsonl"
LATENCY_DIR = "results/latency"
OUT_MD = "results/judge.md"
STRATA = [("ragtruth", "RAGTruth"), ("ragtruth_qa", "RAGTruth QA"), ("ragtruth_summary", "RAGTruth Summary"),
          ("ragbench_pubmedqa", "PubMedQA"), ("ragbench_covidqa", "CovidQA"), ("medhallu", "MedHallu")]
COLD_LOAD_S = 1.0          # a request whose Ollama load_duration exceeds this included a model (re)load
N_BOOT = 2000


# ---- loading --------------------------------------------------------------------------------------------

def load_pass(out_dir: str, pass_name: str):
    """(header, records) of one judge pass, or (None, []) if it was not run. Read-only: a truncated last line is
    ignored here (score_judge.py repairs it on its next start)."""
    path = os.path.join(out_dir, f"predictions_{pass_name}.jsonl")
    if not os.path.exists(path):
        return None, []
    lines, out = open(path, encoding="utf-8").read().split("\n"), []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"{path}: ignoring a truncated last line", file=sys.stderr)
                continue
            raise
    return out[0]["_header"], out[1:]


def restrict_to_subset(subset: list[dict], preds_by_key: dict, name: str, exact: bool = False) -> list[dict]:
    """The method's predictions for exactly the subset rows, in subset order. Raises ValueError (naming the method)
    on a missing key, a label or group_id mismatch, or (exact=True) predictions for rows outside the subset."""
    keys = [r["row_key"] for r in subset]
    missing = [k for k in keys if k not in preds_by_key]
    if missing:
        raise ValueError(f"{name}: {len(missing)} of {len(keys)} subset rows have no prediction (e.g. {missing[0]})")
    if exact:
        extra = set(preds_by_key) - set(keys)
        if extra:
            raise ValueError(f"{name}: {len(extra)} predictions for rows outside the subset")
    out = []
    for r in subset:
        p = preds_by_key[r["row_key"]]
        if int(p["label"]) != int(r["label"]):
            raise ValueError(f"{name}: label differs for {r['row_key']} ({p['label']!r} vs subset {r['label']!r})")
        if str(p["group_id"]) != str(r["group_id"]):
            raise ValueError(f"{name}: group_id differs for {r['row_key']} ({p['group_id']!r} vs {r['group_id']!r})")
        out.append(p)
    return out


def g_ragtruth_by_key(preds: list[dict], general_rows: list[dict]) -> dict:
    """G's RAGTruth test predictions (idx = line in data/unified_v2/test.jsonl, no row key) keyed by RQ1 row key."""
    keys = assign_row_keys(general_rows)
    out = {}
    for p in preds:
        if p["split"] != "test" or p["source"] != "ragtruth":
            continue
        row = general_rows[p["idx"]]
        if row["source"] != "ragtruth" or str(row["group_id"]) != str(p["group_id"]) or int(row["label"]) != int(p["label"]):
            raise ValueError(f"G prediction idx {p['idx']} does not match line {p['idx']} of the general test file")
        out[keys[p["idx"]]] = {**p, "row_key": keys[p["idx"]]}
    return out


def load_g(rq1_root: str, runs_root: str, general_rows: list[dict], clean_rows: list[dict]) -> dict:
    runs = sorted(d for d in os.listdir(rq1_root) if d.startswith("run_seed") and os.path.isdir(os.path.join(rq1_root, d)))
    if not runs:
        raise ValueError(f"no RQ1 runs in {rq1_root}")
    out = {}
    for run in runs:
        metrics = json.load(open(os.path.join(rq1_root, run, "metrics.json")))
        full = [p for p in read_jsonl(os.path.join(rq1_root, run, "predictions.jsonl")) if p["split"] == "test_full"]
        by_key = {p["row_key"]: p for p in derive_clean_predictions(full, clean_rows)}
        by_key.update(g_ragtruth_by_key(read_jsonl(os.path.join(runs_root, run, "predictions.jsonl")), general_rows))
        out[run] = {"threshold": float(metrics["thresholds"]["ragtruth_val"]), "seed": metrics.get("seed"),
                    "by_key": by_key}
    return out


def load_nli(nli_dir: str, clean_rows: list[dict]) -> dict:
    preds = read_jsonl(os.path.join(nli_dir, "predictions.jsonl"))
    metrics = json.load(open(os.path.join(nli_dir, "metrics.json")))
    by_key = {p["row_key"]: p for p in preds if p["split"] == "ragtruth_test"}
    full = [p for p in preds if p["split"] == "clinical_test_full"]
    by_key.update({p["row_key"]: p for p in derive_clean_predictions(full, clean_rows)})
    return {"threshold": float(metrics["thresholds"]["ragtruth_val"]["threshold"]), "model": metrics["model"],
            "by_key": by_key}


# ---- metrics ----------------------------------------------------------------------------------------------

def stratum_mask(rows: list[dict], name: str) -> list[bool]:
    if name.startswith("ragtruth_"):
        return [r["source"] == "ragtruth" and r.get("task") == name.split("_", 1)[1] for r in rows]
    return [r["source"] == name for r in rows]


def _pick(xs, mask):
    return [x for x, m in zip(xs, mask) if m]


def slim(m: dict) -> dict:
    return {"pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"], "f1": m["at_ragtruth_thr"]["f1"],
            "precision": m["at_ragtruth_thr"]["precision"], "recall": m["at_ragtruth_thr"]["recall"],
            "threshold": m["at_ragtruth_thr"]["threshold"]}


def compare_methods(subset: list[dict], judge_recs: list[dict], g_preds: dict, nli_preds: list[dict],
                    g_thr: dict, nli_thr: float) -> dict:
    """Per stratum: judge_metrics, NLI and G (per seed + spread) via src.rq1.subset_metrics at threshold (a)."""
    out = {}
    for name, _ in STRATA:
        mask = stratum_mask(subset, name)
        if not any(mask):
            continue
        rows = _pick(subset, mask)
        n_pos = sum(int(r["label"]) for r in rows)
        block = {"n": len(rows), "n_pos": n_pos, "prevalence": n_pos / len(rows),
                 "judge": judge_metrics(_pick(judge_recs, mask)),
                 "nli": slim(subset_metrics(_pick(nli_preds, mask), nli_thr, nli_thr))}
        per_seed = {run: slim(subset_metrics(_pick(ps, mask), g_thr[run], g_thr[run])) for run, ps in g_preds.items()}
        block["g"] = {"per_seed": per_seed,
                      "spread": {k: (spread([s[k] for s in per_seed.values()])
                                     if all(s[k] is not None for s in per_seed.values()) else None)
                                 for k in ("pr_auc", "roc_auc", "f1")}}
        out[name] = block
    return out


def _f1_ci(recs: list[dict]) -> dict:
    ok = [r for r in recs if r["status"] == "ok"]
    if not ok:
        return {"n": len(recs), "n_ok": 0, "f1": None, "ci": None}
    y = np.array([int(r["label"]) for r in ok])
    yhat = np.array([1.0 if r["verdict"] == "hallucinated" else 0.0 for r in ok])
    g = np.array([str(r["group_id"]) for r in ok])
    ci = cluster_bootstrap_ci(y, yhat, g, {"f1": lambda a, b: thresholded_metrics(a, b, 0.5)["f1"]}, n_boot=N_BOOT)["f1"]
    return {"n": len(recs), "n_ok": len(ok), "n_pos": int(y.sum()), "f1": ci["point"], "ci": ci}


def sanity_check(judge_recs: list[dict], paper_recs: list[dict]) -> dict:
    """MedHallu: F1 of our prompt and of the paper's prompt on the same rows, cluster bootstrap CIs (group_id)."""
    ours = [r for r in judge_recs if r["source"] == "medhallu"]
    if paper_recs and {r["row_key"] for r in paper_recs} != {r["row_key"] for r in ours}:
        raise ValueError("paper pass rows differ from the main pass's MedHallu rows")
    return {"our_prompt": _f1_ci(ours), "paper_prompt": _f1_ci(paper_recs) if paper_recs else None,
            "paper_reference_f1": PAPER_F1_REF, "paper_reference_source": PAPER_F1_SOURCE,
            "bootstrap": f"{N_BOOT} cluster resamples by group_id, percentile 95% CI, seed 0"}


def determinism(main_recs: list[dict], det_recs: list[dict]) -> dict | None:
    if not det_recs:
        return None
    by_key = {r["row_key"]: r for r in main_recs}
    pairs = [(by_key[r["row_key"]], r) for r in det_recs if r["row_key"] in by_key]
    both_ok = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
    out = compare_passes([a["score"] for a, _ in both_ok], [b["score"] for _, b in both_ok])
    out.update({"n_rows": len(pairs), "n_both_ok": len(both_ok),
                "verdict_agreement": sum(a["verdict"] == b["verdict"] for a, b in pairs),
                "raw_identical": sum(a["raw_response"] == b["raw_response"] for a, b in pairs)})
    return out


def judge_latency(records: list[dict], sample_keys: set) -> dict:
    """Latency on the latency-sample rows only (same rows as G / NLI): client wall time per request."""
    recs = [r for r in records if r["row_key"] in sample_keys]
    timed = [{**r, "seconds": r["client_seconds"]} for r in recs]
    server = [{**r, "seconds": r["total_duration_s"]} for r in recs if r.get("total_duration_s") is not None]

    def med(k):
        v = [r[k] for r in recs if r.get(k) is not None]
        return float(np.median(v)) if v else None

    return {"summary": summarize_latency(timed), "server_total_summary": summarize_latency(server) if server else None,
            "n_cold": sum((r.get("load_duration_s") or 0) > COLD_LOAD_S for r in recs), "cold_threshold_s": COLD_LOAD_S,
            "median_prompt_tokens": med("prompt_eval_count"), "median_output_tokens": med("eval_count"),
            "median_prompt_eval_s": med("prompt_eval_duration_s"), "median_eval_s": med("eval_duration_s")}


# ---- formatting ---------------------------------------------------------------------------------------------

def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _g(sp, k):
    s = sp[k]
    if s is None:
        return "n/a"
    return f"{s['mean']:.3f} ± {s['std']:.3f}" if s["std"] is not None else f"{s['mean']:.3f}"


def format_report(m: dict) -> str:
    h = m["judge_header"]
    L = ["# RQ3: LLM judge vs G vs NLI (same rows)", "",
         f"Judge {h['model']} (digest {h['digest'][:19]}, Ollama {h['ollama_version']}), temperature "
         f"{h['options']['temperature']}, seed {h['options']['seed']}, num_ctx {h['options']['num_ctx']}, num_predict "
         f"{h['options']['num_predict']}, prompt sha1 {h['prompt_sha1'][:10]}. Score = signed confidence; F1 from the "
         f"verdict. G = {len(m['g_runs'])} seeds (mean ± SD), F1 at threshold (a); NLI = {m['nli_model']}, F1 at "
         f"threshold (a). Rows: {m['n_rows']} (latency sample + clean CovidQA rows it lacks), natural prevalence. "
         "AUROC is the primary cross-method metric.", "",
         "| stratum | prevalence (n_pos / n) | AUROC judge | AUROC G | AUROC NLI | PR-AUC judge | PR-AUC G | "
         "PR-AUC NLI | F1 judge | F1 G | F1 NLI | judge parse errors | judge distinct scores |",
         "|" + "---|" * 13]
    for name, label in STRATA:
        b = m["strata"].get(name)
        if b is None:
            continue
        j, n, g = b["judge"], b["nli"], b["g"]["spread"]
        L.append(f"| {label} | {b['prevalence']:.3f} ({b['n_pos']} / {b['n']}) | {_f(j['roc_auc'])} | {_g(g, 'roc_auc')} | "
                 f"{_f(n['roc_auc'])} | {_f(j['pr_auc'])} | {_g(g, 'pr_auc')} | {_f(n['pr_auc'])} | {_f(j['f1'])} | "
                 f"{_g(g, 'f1')} | {_f(n['f1'])} | {j['n_parse_errors']} | {j['n_distinct_scores']} |")
    s = m["sanity"]
    ref = s["paper_reference_f1"]

    def ci(x):
        if not x or x["f1"] is None:
            return "not run"
        c = x["ci"]
        return f"{x['f1']:.3f} [{_f(c['lo'])}, {_f(c['hi'])}] (n = {x['n_ok']}/{x['n']})"

    L += ["", "## MedHallu sanity check (same rows)", "",
          "| prompt | F1 [95% CI] | paper reference |", "|---|---|---|",
          f"| ours | {ci(s['our_prompt'])} | |",
          f"| paper | {ci(s['paper_prompt'])} | {_f(ref) if ref is not None else '[CHECK]'} "
          f"{s['paper_reference_source'] or ''} |", "", f"CIs: {s['bootstrap']}."]
    d = m["determinism"]
    L += ["", "## Determinism", "",
          "not run" if d is None else
          f"{d['n_rows']} rows scored twice: verdicts agree {d['verdict_agreement']}/{d['n_rows']}, identical raw "
          f"output {d['raw_identical']}/{d['n_rows']}, max |score diff| {d['max_abs_diff']:.3g}, ranking changes "
          f"{d['ranking_changes']} -> {'PASS' if d['passed'] else 'FAIL'}."]
    lat = m["latency"]
    p = lat["summary"]["pooled"]
    L += ["", "## Judge latency (latency-sample rows, batch size 1)", "",
          f"Client wall time per request on {m['hardware']} via Ollama (Metal): median {p['median_s']:.2f} s, p95 "
          f"{p['p95_s']:.2f} s, throughput {p['throughput_rps']:.3f} req/s (n = {p['n']}). Requests with a model reload "
          f"(load > {lat['cold_threshold_s']} s): {lat['n_cold']}. Median prompt {_f(lat['median_prompt_tokens'], 0)} "
          f"tokens, output {_f(lat['median_output_tokens'], 0)} tokens. G and NLI latencies were measured on the M2 CPU.",
          "", "| stratum | n | median s | p95 s |", "|---|---|---|---|"]
    for k, v in {**lat["summary"]["per_source"], **lat["summary"]["per_task"]}.items():
        L.append(f"| {k} | {v['n']} | {v['median_s']:.2f} | {v['p95_s']:.2f} |")
    if m.get("cost"):
        c = m["cost"]
        L += ["", f"Cost per 1,000 requests: ${c['cost_per_1000']:.4f} at ${c['price_per_hour']}/h ({c['price_source']})."]
    L += ["", "## Notes", "",
          f"- Judge parse errors are excluded from the metrics; F1 with them counted as wrong is in metrics.json.",
          "- Clinical rows are clean test rows; G and NLI predictions are taken from their existing files by row key.",
          f"- Report git {m['git_sha']} (dirty={m['git_dirty']}).", ""]
    return "\n".join(L)


# ---- main -----------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    from scripts.measure_latency import hardware_info
    from src.train import git_state

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--rq1-root", default=RQ1_ROOT)
    ap.add_argument("--runs-root", default=RUNS_ROOT, help="G run dirs holding the RAGTruth test predictions")
    ap.add_argument("--nli-dir", default=NLI_DIR)
    ap.add_argument("--general-test", default=GENERAL_TEST)
    ap.add_argument("--clinical-test", default=CLINICAL_TEST)
    ap.add_argument("--latency-dir", default=LATENCY_DIR)
    ap.add_argument("--latency-tag", default="m2-metal")
    ap.add_argument("--out-md", default=OUT_MD)
    ap.add_argument("--price-per-hour", type=float, default=None)
    ap.add_argument("--price-source", default=None)
    ap.add_argument("--allow-partial", action="store_true", help="report on the rows judged so far (smoke only)")
    args = ap.parse_args(argv)
    if args.price_per_hour is not None and not args.price_source:
        ap.error("--price-source is required with --price-per-hour")

    git = git_state()
    out_dir = os.path.join(args.out_root, model_tag(args.model))
    sub_lines = read_jsonl(os.path.join(out_dir, "subset.jsonl"))
    sub_header, subset = sub_lines[0]["_header"], sub_lines[1:]
    header, main_recs = load_pass(out_dir, "main")
    if header is None:
        sys.exit(f"no main pass in {out_dir}")
    _, det_recs = load_pass(out_dir, "determinism")
    _, paper_recs = load_pass(out_dir, "paper")
    if len(main_recs) != len(subset):
        if not args.allow_partial:
            sys.exit(f"main pass has {len(main_recs)} of {len(subset)} rows; finish it (or --allow-partial for a smoke)")
        judged = {r["row_key"] for r in main_recs}
        subset = [r for r in subset if r["row_key"] in judged]

    clean_rows = read_jsonl(args.clinical_test)
    general_rows = read_jsonl(args.general_test)
    g = load_g(args.rq1_root, args.runs_root, general_rows, clean_rows)
    nli = load_nli(args.nli_dir, clean_rows)
    judge_list = restrict_to_subset(subset, {r["row_key"]: r for r in main_recs}, "judge", exact=True)
    g_preds = {run: restrict_to_subset(subset, d["by_key"], f"G {run}") for run, d in g.items()}
    nli_preds = restrict_to_subset(subset, nli["by_key"], "NLI")

    sample_keys = {r["row_key"] for r in read_jsonl(sub_header["sample"])[1:]}
    lat = judge_latency(main_recs, sample_keys)
    hw = hardware_info("ollama-metal")
    cost = None
    if args.price_per_hour is not None:
        qps = lat["summary"]["pooled"]["throughput_rps"]
        cost = {"price_per_hour": args.price_per_hour, "price_source": args.price_source, "qps_batch1": qps,
                "cost_per_1000": cost_per_1000(args.price_per_hour, qps),
                "formula": "price_per_hour / (qps * 3600) * 1000 (AE-1 §3.6, Luna)"}

    m = {"judge_header": {k: v for k, v in header.items() if k != "model_info"}, "model_info": header["model_info"],
         "subset": sub_header, "n_rows": len(subset), "g_runs": {run: {"threshold": d["threshold"], "seed": d["seed"]}
                                                                for run, d in g.items()},
         "nli_model": nli["model"], "nli_threshold": nli["threshold"],
         "strata": compare_methods(subset, judge_list, g_preds, nli_preds, {r: d["threshold"] for r, d in g.items()},
                                   nli["threshold"]),
         "sanity": sanity_check(judge_list, paper_recs), "determinism": determinism(main_recs, det_recs),
         "latency": lat, "cost": cost, "hardware": f"{hw['cpu_model']}, {hw['memory_gb']} GB",
         "partial": len(subset) != sub_header["n_rows"], **git,
         "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    if not m["partial"]:
        lat_file = {"method": "judge", "model_id": header["model"], "digest": header["digest"],
                    "ollama_version": header["ollama_version"], "tag": args.latency_tag, "hardware": hw,
                    "sample": {"path": sub_header["sample"], "sha1": sub_header["sample_sha1"]},
                    "warmup": header["warmup"], "batch_size": 1,
                    "timing": "client wall time per /api/generate call (prompt in -> JSON out); warm-up unrecorded",
                    "summary": lat["summary"], "server_total_summary": lat["server_total_summary"],
                    "n_cold": lat["n_cold"], "cost": cost, **git, "created_utc": m["created_utc"]}
        with open(os.path.join(args.latency_dir, f"judge_{args.latency_tag}.json"), "w") as f:
            json.dump(lat_file, f, indent=2)
    text = format_report(m)
    if not m["partial"]:
        with open(args.out_md, "w") as f:
            f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
