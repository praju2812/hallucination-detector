"""Paired cluster bootstrap of method differences (AUROC, PR-AUC) on the same test rows.

Reads existing per-row predictions only; nothing is rescored:
    G clinical      results/rq1/<G run>/predictions.jsonl (test_full) -> clean test via derive_clean_predictions
    C, G+C clinical runs/<run>/predictions.jsonl (test_full), row keys attached from the data files
    G, C, G+C RAGTruth   runs/<run>/predictions.jsonl (test, RAGTruth rows)
    NLI             results/nli/<model>/predictions.jsonl (clinical_test_full, ragtruth_test)

Comparisons, signed other minus reference: NLI - G, NLI - G+C, C - G, G+C - G. Per seed, plus a seed-averaged
paired bootstrap and a descriptive mean +/- SD of the per-seed differences.

Every method's point PR-AUC and AUROC is checked against the value already in results/rq2 or results/nli.

Writes results/paired_bootstrap.json and results/paired_bootstrap.md.
Run: python -m scripts.report_paired_bootstrap
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.report_rq1 import NAMES as CLIN_NAMES
from scripts.report_rq1 import SOURCES as CLIN_SOURCES
from scripts.report_rq2 import attach_row_info, check_reportable, load_runs, split_files
from src.paired_bootstrap import align_predictions, paired_cluster_bootstrap
from src.rq1 import derive_clean_predictions, spread
from src.train import git_state
from utils.io import read_jsonl

SEEDS = [42, 43, 44]
EXPERIMENTS = ("G", "C", "G+C")
SOURCES = CLIN_SOURCES + ["ragtruth"]
NAMES = {**CLIN_NAMES, "ragtruth": "RAGTruth"}
TEST_LABEL = {**{s: "clean clinical test" for s in CLIN_SOURCES}, "ragtruth": "test, unified_v2"}

METRICS = {
    "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
    "pr_auc": lambda y, p: float(average_precision_score(y, p)),
}
METRIC_NAMES = {"roc_auc": "AUROC", "pr_auc": "PR-AUC"}

# other minus ref; positive = other better
COMPARISONS = [
    {"name": "NLI - G", "ref": "G", "other": "NLI"},
    {"name": "NLI - G+C", "ref": "G+C", "other": "NLI"},
    {"name": "C - G", "ref": "G", "other": "C"},
    {"name": "G+C - G", "ref": "G", "other": "G+C"},
]

# Fixed before the run (Prajakta, 30 Nov 2026). Everything else is secondary.
PRIMARY = {
    ("G+C - G", "ragbench_pubmedqa", "roc_auc"),
    ("G+C - G", "ragtruth", "roc_auc"),
    ("NLI - G", "ragbench_pubmedqa", "roc_auc"),
    ("NLI - G", "ragtruth", "roc_auc"),
}
N_INTERVALS = len(COMPARISONS) * len(SOURCES) * len(METRICS)

ABS_TOL = 1e-9
NLI_SPLITS = {"clinical_test_full": "test_full", "ragtruth_test": "ragtruth_test"}


def is_primary(comparison: str, source: str, metric: str) -> bool:
    return (comparison, source, metric) in PRIMARY


# ---- pairing and checks -------------------------------------------------------------------------

def pair_by_seed(entries: list[dict]) -> dict[str, dict[int, dict]]:
    """{experiment: {seed: entry}} for entries with "experiment", "seed", "run".
    Raises ValueError unless each of EXPERIMENTS has exactly one run for each of SEEDS and nothing else."""
    out: dict[str, dict[int, dict]] = {e: {} for e in EXPERIMENTS}
    for x in entries:
        exp, seed = x["experiment"], int(x["seed"])
        if exp not in out:
            raise ValueError(f"{x['run']}: experiment {exp!r} not in {EXPERIMENTS}")
        if seed not in SEEDS:
            raise ValueError(f"{x['run']}: seed {seed} not in {SEEDS}")
        if seed in out[exp]:
            raise ValueError(f"{exp} seed {seed}: two runs ({out[exp][seed]['run']}, {x['run']})")
        out[exp][seed] = x
    for exp, by_seed in out.items():
        missing = [s for s in SEEDS if s not in by_seed]
        if missing:
            raise ValueError(f"{exp}: no run for seed(s) {missing}")
    return out


def check_points(preds: list[dict], recorded: dict, label: str) -> None:
    """Raise ValueError unless PR-AUC and AUROC from `preds` equal the recorded values (abs tol 1e-9)."""
    y = np.array([int(p["label"]) for p in preds])
    pr = np.array([float(p["prob"]) for p in preds])
    for m, fn in METRICS.items():
        got, want = fn(y, pr), recorded[m]
        if not math.isclose(got, want, rel_tol=0.0, abs_tol=ABS_TOL):
            raise ValueError(f"{label}: {m} from predictions {got!r} != recorded {want!r}")


def _by_source(clean: list[dict], ragtruth: list[dict]) -> dict[str, list[dict]]:
    sets = {s: [p for p in clean if p["source"] == s] for s in CLIN_SOURCES}
    sets["ragtruth"] = ragtruth
    for s, ps in sets.items():
        if not ps:
            raise ValueError(f"no {s} predictions")
    return sets


# ---- loading ----------------------------------------------------------------------------------

def _load_json(path):
    with open(path) as f:
        return json.load(f)


def load_supervised(runs_root: str, rq1_root: str, rq2_root: str, clean_rows: list[dict]) -> tuple[dict, dict]:
    """({exp: {seed: {source: preds}}}, {exp: {seed: run name}}), with every point checked against results/rq2."""
    runs = [r for r in load_runs(runs_root) if r["snap"].get("experiment") in EXPERIMENTS]
    for r in runs:
        check_reportable(r, rq1_root)
    paired = pair_by_seed([{"experiment": r["snap"]["experiment"], "seed": r["snap"]["seed"], "run": r["name"], "r": r}
                           for r in runs])
    cache: dict[str, list[dict]] = {}

    def rows(path):
        if path not in cache:
            cache[path] = read_jsonl(path)
        return cache[path]

    methods: dict = {}
    names: dict = {}
    for exp in EXPERIMENTS:
        methods[exp], names[exp] = {}, {}
        for seed in SEEDS:
            r = paired[exp][seed]["r"]
            name = r["name"]
            files = split_files(r["snap"]["config"]["data"])
            attached = attach_row_info(read_jsonl(r["preds_path"]),
                                       {s: [row for f in fs for row in rows(f)] for s, fs in files.items()})
            ragtruth = [p for p in attached if p["split"] == "test" and p["source"] == "ragtruth"]
            if exp == "G":
                full = [p for p in read_jsonl(os.path.join(rq1_root, name, "predictions.jsonl"))
                        if p["split"] == "test_full"]
            else:
                full = [p for p in attached if p["split"] == "test_full"]
            sets = _by_source(derive_clean_predictions(full, clean_rows), ragtruth)

            rec = _load_json(os.path.join(rq2_root, name, "metrics.json"))
            if rec.get("experiment") != exp or rec.get("seed") != seed:
                raise ValueError(f"{rq2_root}/{name}: experiment/seed {rec.get('experiment')}/{rec.get('seed')}, "
                                 f"expected {exp}/{seed}")
            for s in CLIN_SOURCES:
                check_points(sets[s], rec["test_clean"][s], f"{name} {s}")
            check_points(sets["ragtruth"], rec["general"]["ragtruth"], f"{name} ragtruth")
            methods[exp][seed], names[exp][seed] = sets, name
    return methods, names


def load_nli(nli_dir: str, clean_rows: list[dict]) -> dict[str, list[dict]]:
    """{source: preds} for NLI, checked against nli_dir/metrics.json."""
    scoring = _load_json(os.path.join(nli_dir, "scoring.json"))
    if scoring.get("limit") is not None:
        raise ValueError(f"{nli_dir}: scored with --limit {scoring['limit']} (smoke output); not reportable")
    preds = read_jsonl(os.path.join(nli_dir, "predictions.jsonl"))
    full = [p for p in preds if p["split"] == "clinical_test_full"]
    ragtruth = [p for p in preds if p["split"] == "ragtruth_test"]
    sets = _by_source(derive_clean_predictions(full, clean_rows), ragtruth)
    rec = _load_json(os.path.join(nli_dir, "metrics.json"))
    for s in CLIN_SOURCES:
        check_points(sets[s], rec["test_clean"][s], f"NLI {s}")
    check_points(sets["ragtruth"], rec["ragtruth_test"], "NLI ragtruth")
    return sets


# ---- computing ----------------------------------------------------------------------------------

def seed_summary(per_seed: list[dict]) -> dict:
    """Descriptive across-seed summary of per-seed bootstrap results:
    {metric: {mean, std, min, max (of the point differences), n_seeds, n_ci_excluding_zero}}."""
    out = {}
    for m in METRICS:
        diffs = [r[m]["diff"] for r in per_seed]
        excl = sum(d["lo"] is not None and (d["lo"] > 0 or d["hi"] < 0) for d in diffs)
        out[m] = {**spread([d["point"] for d in diffs]), "n_seeds": len(diffs), "n_ci_excluding_zero": int(excl)}
    return out


def _preds(methods: dict, method: str, seed: int | None) -> list[dict]:
    return methods["NLI"][None] if method == "NLI" else methods[method][seed]


def compute_source(source: str, methods: dict, boot_fn, n_boot: int, boot_seed: int, alpha: float = 0.05) -> dict:
    """All comparisons for one source.

    methods: {"G"|"C"|"G+C": {seed: preds}, "NLI": {None: preds}}, preds for THIS source only.
    boot_fn: paired_cluster_bootstrap (tests pass a stub). Same n_boot and boot_seed for every call, so every
    comparison in a source uses identical resamples (the rows, hence the groups, are the same everywhere).
    """
    comparisons = []
    info = None
    for comp in COMPARISONS:
        ref, other = comp["ref"], comp["other"]
        per_seed = []
        for s in SEEDS:
            y, g, (p_ref, p_other) = align_predictions(_preds(methods, ref, s), _preds(methods, other, s))
            res = boot_fn(y, g, [p_ref], [p_other], METRICS, n_boot=n_boot, seed=boot_seed, alpha=alpha)
            per_seed.append({"seed": s, "result": res})
        ref_lists = [_preds(methods, ref, s) for s in SEEDS]
        other_lists = [methods["NLI"][None]] if other == "NLI" else [_preds(methods, other, s) for s in SEEDS]
        y, g, probs = align_predictions(*ref_lists, *other_lists)
        res = boot_fn(y, g, probs[:len(ref_lists)], probs[len(ref_lists):], METRICS,
                      n_boot=n_boot, seed=boot_seed, alpha=alpha)
        if info is None:
            info = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean()),
                    "n_groups": int(len(np.unique(g)))}
        elif info["n"] != len(y):
            raise ValueError(f"{source}: {comp['name']} has {len(y)} rows, earlier comparisons {info['n']}")
        comparisons.append({
            "name": comp["name"], "ref": ref, "other": other,
            "per_seed": per_seed,
            "summary": {"seed_averaged": res,
                        "descriptive": seed_summary([x["result"] for x in per_seed]),
                        "primary": {m: is_primary(comp["name"], source, m) for m in METRICS}},
        })
    return {"source": source, "test": TEST_LABEL[source], **info, "comparisons": comparisons}


# ---- report ------------------------------------------------------------------------------------

def _f(v, nd=4, sign=False):
    if v is None:
        return "n/a"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _diff(d) -> str:
    return f"{_f(d['point'], sign=True)} [{_f(d['lo'], sign=True)}, {_f(d['hi'], sign=True)}]"


def _sd(v):
    return "n/a" if v is None else f"{v:.4f}"


def format_report(out: dict) -> str:
    srcs = out["sources"]
    lines = [
        "# Paired cluster bootstrap: method differences on the same rows",
        "",
        f"Report git {out['report_git_sha']} (dirty: {out['report_git_dirty']}). Existing per-row predictions only; "
        "nothing rescored. Each method's point PR-AUC and AUROC was checked against results/rq2 or results/nli.",
        "",
        "## How to read this",
        "",
        "- Differences are **other minus reference** (NLI - G, NLI - G+C, C - G, G+C - G): positive means the "
        "other method scores higher.",
        f"- Percentile bootstrap over group_id clusters, B = {out['n_boot']}, RNG seed {out['boot_seed']}. One draw "
        "of groups per resample is shared by both methods (the pairing). The same seed is used for every "
        "comparison, so all comparisons within a source use identical resamples. Resamples with one class only are "
        "skipped (n_valid).",
        f"- **Multiplicity.** {N_INTERVALS} intervals are computed ({len(COMPARISONS)} comparisons x "
        f"{len(SOURCES)} sources x {len(METRICS)} metrics, the seed-averaged intervals), with no multiplicity "
        f"correction. {len(SEEDS) * N_INTERVALS} per-seed intervals ({len(SEEDS)} seeds x {N_INTERVALS}) are also "
        "shown as supporting detail and are not interpreted individually.",
        "- **Primary cells, fixed before the run (30 Nov 2026):** AUROC for G+C - G and NLI - G, on clean "
        "PubMedQA and on RAGTruth test. All other cells are secondary and are reported without interpretation of "
        "single intervals.",
        "- **Seeds.** Seed numbers are matched across experiments (C - G, G+C - G) only as a labelling convention: "
        "G, C and G+C are trained on different data, so seed 42 of one is not paired randomness with seed 42 of "
        "another. The seed-averaged CI does not depend on the matching. NLI is deterministic and needs no seed "
        "matching; NLI - G and NLI - G+C compare the one NLI score set with each seed.",
        "- **Seed-averaged CI** = in each resample, mean over seeds of the other method's metric minus mean over "
        "seeds of the reference's. It reflects test-set sampling only, not training-seed variance; the per-seed "
        "mean +/- SD and the count of per-seed CIs excluding 0 show the seed variation.",
        "- Clinical sources use the clean clinical test (data/clinical/test.jsonl); RAGTruth uses the RAGTruth rows "
        "of data/unified_v2/test.jsonl.",
        "",
        "## Primary comparisons",
        "",
        "| Comparison | Test set | Metric | Ref (mean of seeds) | Other | Diff, seed-averaged [95% CI] | "
        "Per-seed diff mean +/- SD | Per-seed CIs excluding 0 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for comp_name, source, m in sorted(PRIMARY, key=lambda t: (SOURCES.index(t[1]), t[0])):
        if source not in srcs:
            continue
        c = next(x for x in srcs[source]["comparisons"] if x["name"] == comp_name)
        b, d = c["summary"]["seed_averaged"][m], c["summary"]["descriptive"][m]
        lines.append(f"| {comp_name} | {NAMES[source]} ({srcs[source]['test']}) | {METRIC_NAMES[m]} | "
                     f"{_f(b['ref']['point'])} | {_f(b['other']['point'])} | {_diff(b['diff'])} | "
                     f"{_f(d['mean'], sign=True)} +/- {_sd(d['std'])} | {d['n_ci_excluding_zero']} of {d['n_seeds']} |")

    for source in SOURCES:
        if source not in srcs:
            continue
        r = srcs[source]
        lines += [
            "",
            f"## {NAMES[source]} ({r['test']})",
            "",
            f"n = {r['n']}, positives = {r['n_pos']} (prevalence {r['prevalence']:.3f}), groups = {r['n_groups']}.",
            "",
            "### Summary across seeds",
            "",
            "| Comparison | Metric | Ref (mean of seeds) | Other | Diff, seed-averaged [95% CI] | n_valid | "
            "Per-seed diff mean +/- SD | Per-seed CIs excluding 0 | Cell |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in r["comparisons"]:
            for m in METRICS:
                b, d = c["summary"]["seed_averaged"][m], c["summary"]["descriptive"][m]
                flag = "**primary**" if c["summary"]["primary"][m] else "secondary"
                lines.append(f"| {c['name']} | {METRIC_NAMES[m]} | {_f(b['ref']['point'])} | {_f(b['other']['point'])} | "
                             f"{_diff(b['diff'])} | {b['n_valid']} | {_f(d['mean'], sign=True)} +/- {_sd(d['std'])} | "
                             f"{d['n_ci_excluding_zero']} of {d['n_seeds']} | {flag} |")
        lines += [
            "",
            "### Per seed",
            "",
            "Seed = the trained model's seed (for NLI comparisons, the seed of G or G+C).",
            "",
            "| Comparison | Seed | Metric | Ref | Other | Diff [95% CI] | n_valid |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in r["comparisons"]:
            for x in c["per_seed"]:
                for m in METRICS:
                    b = x["result"][m]
                    lines.append(f"| {c['name']} | {x['seed']} | {METRIC_NAMES[m]} | {_f(b['ref']['point'])} | "
                                 f"{_f(b['other']['point'])} | {_diff(b['diff'])} | {b['n_valid']} |")
    return "\n".join(lines) + "\n"


# ---- main ---------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--rq1-root", default="results/rq1")
    ap.add_argument("--rq2-root", default="results/rq2")
    ap.add_argument("--nli-dir", default="results/nli/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    ap.add_argument("--clean-test", default="data/clinical/test.jsonl")
    ap.add_argument("--out-json", default="results/paired_bootstrap.json")
    ap.add_argument("--out-md", default="results/paired_bootstrap.md")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args(argv)
    g = git_state()           # read once, before anything is written

    clean_rows = read_jsonl(args.clean_test)
    supervised, run_names = load_supervised(args.runs_root, args.rq1_root, args.rq2_root, clean_rows)
    nli = load_nli(args.nli_dir, clean_rows)
    print("loaded and checked: " + ", ".join(f"{e} {run_names[e]}" for e in EXPERIMENTS) + ", NLI", file=sys.stderr)

    sources = {}
    for source in SOURCES:
        methods = {e: {s: supervised[e][s][source] for s in SEEDS} for e in EXPERIMENTS}
        methods["NLI"] = {None: nli[source]}
        sources[source] = compute_source(source, methods, paired_cluster_bootstrap, args.n_boot, args.boot_seed)
        print(f"  {source}: done", file=sys.stderr)

    out = {
        "n_boot": args.n_boot, "boot_seed": args.boot_seed, "alpha": 0.05,
        "direction": "other minus ref",
        "n_intervals": N_INTERVALS,
        "multiplicity_correction": None,
        "primary": sorted([list(t) for t in PRIMARY]),
        "inputs": {"runs": {e: {str(s): n for s, n in run_names[e].items()} for e in EXPERIMENTS},
                   "runs_root": args.runs_root, "rq1_root": args.rq1_root, "rq2_root": args.rq2_root,
                   "nli_dir": args.nli_dir, "clean_test": args.clean_test},
        "report_git_sha": g["git_sha"], "report_git_dirty": g["git_dirty"],
        "sources": sources,
    }
    text = format_report(out)
    for path in (args.out_json, args.out_md):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    with open(args.out_md, "w") as f:
        f.write(text)
    print(text)
    print(f"wrote {args.out_json} and {args.out_md}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
