"""Dissertation figures from the committed results files (plumbing; no metric is computed or typed here).

Every plotted number is read from a results JSON; mean and SD across seeds use src.rq1.spread (sample SD, n - 1),
so the figures agree with results/rq2.md and results/judge.md.

    rq1_transfer_auroc   G's AUROC: RAGTruth test (runs/<G run>/metrics.json) and the three clean clinical test
                         sources (results/rq1/<G run>.json, test_clean). Mean +/- SD across seeds.
    rq2_adaptation       G, C, G+C per source: AUROC panel and PR-AUC panel (each source's prevalence marked).
                         Clean clinical test (results/rq2/<run>.json "test") plus RAGTruth ("general").
    rq3_frontier         On the judge rows (results/judge/<model>/metrics.json strata): AUROC against median
                         latency per request (results/latency/*.json, per-source median, batch 1), log x.
                         Two panels: clean PubMedQA, RAGTruth. Marker shape = hardware; one shared legend; cost
                         per 1,000 requests annotated at the T4 points the latency files price. G, C and G+C share
                         G's T4 latency and are dodged on the plot only (DODGE); the manifest keeps the measured
                         latency. The manifest records the half-width of the judge's paired interval against G+C
                         (judge metrics bootstrap) for the caption.
    rq1 and rq2 bars also show each seed as a dot.
    rq2_pointrange       The RQ2 data as point ranges: mean, +/- SD and each seed; AUROC (from 0.4) above PR-AUC.
    paired_forest        Seed-averaged paired-bootstrap AUROC differences with 95% CIs: the primary cells
                         (results/paired_bootstrap.json), then Judge - G+C per source on the 405 judge rows.
    input_lengths        Untruncated encoded input length of general and clinical train rows
                         (results/analysis_2026-12-02/input_lengths.jsonl.gz), with the 1,024 window, mean + 2 SD, p95.
    g_score_distributions  G seed 43's probabilities on RAGTruth test and each clean clinical test, by label, with its
                         RAGTruth-validation and clinical-validation thresholds (results/rq1/<run>/metrics.json).
    latency_box          Per-request latency per method and hardware (results/latency/*_requests.jsonl, judge
                         client_seconds on the latency-sample rows); box medians equal the latency JSON medians.

Output (--out, default results/figures): <name>.pdf and <name>.png (300 dpi) per figure, and manifest.json
(input files with sha1, git state read once at start, every plotted value).

Run from the repo root (needs requirements-figures.txt):
    python -m scripts.make_figures
"""

import argparse
import glob
import hashlib
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.rq1 import spread  # noqa: E402
from src.train import git_state  # noqa: E402

CLINICAL = ["ragbench_pubmedqa", "ragbench_covidqa", "medhallu"]
SOURCES = ["ragtruth"] + CLINICAL                      # bar order in RQ1 and RQ2
EXPERIMENTS = ["G", "C", "G+C"]
FRONTIER_STRATA = ["ragbench_pubmedqa", "ragtruth"]    # RQ3 panel order
DISPLAY = {"ragtruth": "RAGTruth", "ragbench_pubmedqa": "PubMedQA", "ragbench_covidqa": "CovidQA",
           "medhallu": "MedHallu"}

# Okabe-Ito palette (colour-blind safe), one fixed colour per method across all figures.
COLOURS = {"G": "#0072B2", "C": "#E69F00", "G+C": "#009E73", "NLI": "#CC79A7", "Judge": "#D55E00"}
# Hardware by latency-file tag: legend name and marker shape.
HARDWARE = {"t4": ("T4 GPU", "o"), "m2-cpu": ("M2 CPU", "^"), "m2-metal": ("M2 GPU", "s")}
# RQ3 points: (method shown, latency file stem, key in judge strata). C and G+C have G's architecture and input
# length, so they reuse G's T4 measurement; G and NLI are also shown on the M2 CPU, beside the judge's M2 GPU.
FRONTIER_POINTS = [("G", "g_t4", "g"), ("C", "g_t4", "c"), ("G+C", "g_t4", "gc"), ("NLI", "nli_t4", "nli"),
                   ("G", "g_m2-cpu", "g"), ("NLI", "nli_m2-cpu", "nli"), ("Judge", "judge_m2-metal", "judge")]
SEED_KEYS = {"g", "c", "gc"}  # strata entries holding a seed spread rather than one value
# G, C and G+C sit at the same (G's) T4 latency; on the plot only, they are spread by these multiplicative factors
# on the log x axis so the three markers do not overlap. The data and manifest keep the measured latency.
DODGE = {"G": 1 / 1.2, "C": 1.0, "G+C": 1.2}
FRONTIER_YLIM = (0.25, 1.0)
JUDGE_CI_COMPARISON = "Judge - G+C"  # manifest only: the judge's paired interval against G+C, for the caption

STYLE = {
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "errorbar.capsize": 3,
    "legend.frameon": False,
    "pdf.fonttype": 42,   # embed TrueType: text stays selectable in the PDF
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
}
DPI = 300
BAR_KW = {"edgecolor": "black", "linewidth": 0.5, "error_kw": {"elinewidth": 0.8, "capthick": 0.8}}


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(d: dict, keys: list, where: str):
    """d[k1][k2]...; ValueError naming the file and the missing key (a missing source must not be skipped)."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            raise ValueError(f"{where}: missing {'.'.join(keys)}")
        d = d[k]
    return d


def _same(values: list, what: str):
    """The one value all runs agree on (prevalence, n, n_pos); ValueError if they differ."""
    if len(set(values)) != 1:
        raise ValueError(f"{what} differs across runs: {sorted(set(values))}")
    return values[0]


def fmt_cost(cost: float) -> str:
    """Cost per 1,000 requests in USD, 2 significant figures, trailing zeros kept (0.0104 -> "0.010")."""
    return f"{cost:#.2g}".rstrip(".")


# ---- loaders --------------------------------------------------------------------------------------------------

def g_runs(runs_root: str) -> list[str]:
    """Run folder names under runs_root whose config_snapshot.json says experiment G, sorted."""
    out = []
    for snap in sorted(glob.glob(os.path.join(runs_root, "*", "config_snapshot.json"))):
        if _load(snap).get("experiment") == "G":
            out.append(os.path.basename(os.path.dirname(snap)))
    if not out:
        raise ValueError(f"no G runs under {runs_root}")
    return out


def load_rq1(runs_root: str, rq1_root: str) -> dict:
    """G per seed: AUROC on RAGTruth test and on each clean clinical test source.

    Returns {"runs", "seeds", "auroc": {source: [per run]}, "n": {source}, "n_pos": {source}, "inputs": [paths]}.
    """
    runs = g_runs(runs_root)
    auroc = {s: [] for s in SOURCES}
    n, n_pos, seeds, inputs = {s: [] for s in SOURCES}, {s: [] for s in SOURCES}, [], []
    for run in runs:
        mpath, rpath = os.path.join(runs_root, run, "metrics.json"), os.path.join(rq1_root, run + ".json")
        m, r = _load(mpath), _load(rpath)
        inputs += [mpath, rpath]
        seeds.append(r.get("seed", m.get("seed")))
        cells = {"ragtruth": (_get(m, ["per_source", "ragtruth"], mpath))}
        for s in CLINICAL:
            cells[s] = _get(r, ["test_clean", s], rpath)
        for s, c in cells.items():
            auroc[s].append(_get(c, ["roc_auc"], f"{run} {s}"))
            n[s].append(c.get("n"))
            n_pos[s].append(c.get("n_pos"))
    return {"runs": runs, "seeds": seeds, "auroc": auroc,
            "n": {s: _same(v, f"n for {s}") for s, v in n.items()},
            "n_pos": {s: _same(v, f"n_pos for {s}") for s, v in n_pos.items()}, "inputs": inputs}


def load_rq2(rq2_root: str) -> dict:
    """Per experiment and source, per run: AUROC and PR-AUC on clean clinical test and RAGTruth test.

    Returns {"runs": {exp: [run]}, "roc_auc": {exp: {source: [..]}}, "pr_auc": {...},
             "prevalence"/"n"/"n_pos": {source}, "inputs": [paths]}.
    Prevalence, n and n_pos must agree across every run (same test rows for G, C and G+C).
    """
    paths = sorted(glob.glob(os.path.join(rq2_root, "*.json")))
    if not paths:
        raise ValueError(f"no run files under {rq2_root}")
    out = {"runs": {e: [] for e in EXPERIMENTS}, "inputs": paths,
           "roc_auc": {e: {s: [] for s in SOURCES} for e in EXPERIMENTS},
           "pr_auc": {e: {s: [] for s in SOURCES} for e in EXPERIMENTS}}
    shared = {k: {s: [] for s in SOURCES} for k in ("prevalence", "n", "n_pos")}
    for p in paths:
        rec = _load(p)
        exp = rec.get("experiment")
        if exp not in EXPERIMENTS:
            raise ValueError(f"{p}: experiment {exp!r} not in {EXPERIMENTS}")
        out["runs"][exp].append(rec.get("run", os.path.basename(p)[:-5]))
        for s in SOURCES:
            cell = _get(rec, ["general", "ragtruth"] if s == "ragtruth" else ["test", s], p)
            for metric in ("roc_auc", "pr_auc"):
                out[metric][exp][s].append(_get(cell, [metric], f"{p} {s}"))
            for k in shared:
                shared[k][s].append(_get(cell, [k], f"{p} {s}"))
    for e in EXPERIMENTS:
        if not out["runs"][e]:
            raise ValueError(f"no {e} runs under {rq2_root}")
    for k, by_src in shared.items():
        out[k] = {s: _same(v, f"{k} for {s}") for s, v in by_src.items()}
    return out


def load_frontier(judge_metrics: str, latency_dir: str) -> dict:
    """Per stratum, one point per (method, hardware): AUROC (seed mean and SD for G, C, G+C) on the judge rows,
    per-source median latency, cost per 1,000 where priced.

    Guards: every latency file was measured on the sample the judge subset was built from (sample sha1), and on
    the same number of rows of that source as the accuracy stratum; G's latency run is one of the G runs.
    Returns {"strata": {src: {"n", "n_pos", "prevalence", "points": [..]}}, "inputs": [paths]}.
    """
    jm = _load(judge_metrics)
    sample_sha = _get(jm, ["subset", "sample_sha1"], judge_metrics)
    g_runs_judged = set(_get(jm, ["runs", "g"], judge_metrics))
    inputs, lat = [judge_metrics], {}
    for _, stem, _ in FRONTIER_POINTS:
        if stem in lat:
            continue
        p = os.path.join(latency_dir, stem + ".json")
        d = _load(p)
        if _get(d, ["sample", "sha1"], p) != sample_sha:
            raise ValueError(f"{stem}: sample sha1 {d['sample']['sha1']} != judge subset sample {sample_sha}")
        if d.get("method") == "g" and str(d.get("model_id", "")).split("@")[0] not in g_runs_judged:
            raise ValueError(f"{stem}: model {d.get('model_id')} is not one of the judged G runs")
        if d.get("tag") not in HARDWARE:
            raise ValueError(f"{stem}: unknown hardware tag {d.get('tag')!r}")
        lat[stem] = d
        inputs.append(p)

    strata = {}
    for src in FRONTIER_STRATA:
        st = _get(jm, ["strata", src], judge_metrics)
        points = []
        for method, stem, key in FRONTIER_POINTS:
            d = lat[stem]
            ps = _get(d, ["summary", "per_source", src], stem)
            if ps.get("n") != st.get("n"):
                raise ValueError(f"{stem} {src}: latency rows {ps.get('n')} != accuracy rows {st.get('n')}")
            if key in SEED_KEYS:
                sp = _get(st, [key, "spread", "roc_auc"], f"{judge_metrics} {src}")
                auroc, sd = sp["mean"], sp["std"]
            else:
                auroc, sd = _get(st, [key, "roc_auc"], f"{judge_metrics} {src}"), None
            cost = ((d.get("cost") or {}).get("per_source_cost_per_1000") or {}).get(src)
            hw = HARDWARE[d["tag"]][0]
            factor = DODGE[method] if stem == "g_t4" else 1.0
            points.append({"method": method, "latency_file": stem, "hardware": hw, "tag": d["tag"],
                           "auroc": auroc, "auroc_sd": sd, "median_latency_s": ps["median_s"],
                           "x_offset_factor": factor, "plot_x": ps["median_s"] * factor,
                           "cost_per_1000": cost, "label": f"{method} ({hw})"})
        comps = [c for c in _get(jm, ["bootstrap", "sources", src, "comparisons"], judge_metrics)
                 if c.get("name") == JUDGE_CI_COMPARISON]
        if len(comps) != 1:
            raise ValueError(f"{judge_metrics} {src}: expected one {JUDGE_CI_COMPARISON!r} comparison")
        diff = _get(comps[0], ["summary", "seed_averaged", "roc_auc", "diff"], f"{judge_metrics} {src}")
        strata[src] = {"n": st["n"], "n_pos": st["n_pos"], "prevalence": st["prevalence"], "points": points,
                       "judge_vs_gc_auroc_ci": {"comparison": JUDGE_CI_COMPARISON, "lo": diff["lo"],
                                                "hi": diff["hi"], "half_width": (diff["hi"] - diff["lo"]) / 2}}
    return {"strata": strata, "inputs": inputs}


# ---- plots ----------------------------------------------------------------------------------------------------

def _chance(ax):
    ax.axhline(0.5, color="#555555", linestyle=":", linewidth=0.8, zorder=1, gid="chance")


def _bar_stats(values: dict) -> tuple[list, list]:
    """Per source in SOURCES order: (means, SDs) via src.rq1.spread; SD None (one run) is drawn as no bar."""
    sp = [spread(values[s]) for s in SOURCES]
    return [x["mean"] for x in sp], [x["std"] if x["std"] is not None else 0.0 for x in sp]


def _seed_dots(ax, xs: list, values: dict):
    """One small dot per seed on each bar (x = bar centre), drawn over the bar and its SD error bar."""
    pts = [(x, v) for x, s in zip(xs, SOURCES) for v in values[s]]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=7, color="black", linewidths=0, zorder=4,
               gid="seeds", label="_nolegend_")


def _source_ticks(d: dict) -> list[str]:
    """Tick label per source: name, test set (RAGTruth test or clean clinical test), n."""
    return [f"{DISPLAY[s]}\n{'test' if s == 'ragtruth' else 'clean test'}\nn={d['n'][s]}" for s in SOURCES]


SEED_HANDLE = dict(linestyle="none", marker="o", markersize=3, color="black")
CHANCE_HANDLE = dict(color="#555555", linestyle=":", linewidth=0.8)
CHANCE_LABEL = "chance (AUROC 0.5)"


@matplotlib.rc_context(STYLE)
def plot_rq1(d: dict):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    means, sds = _bar_stats(d["auroc"])
    x = list(range(len(SOURCES)))
    ax.bar(x, means, yerr=sds, width=0.6, color=COLOURS["G"], label="G", **BAR_KW)
    _seed_dots(ax, x, d["auroc"])
    _chance(ax)
    ax.set_xticks(x, _source_ticks(d))
    ax.set_ylim(0, 1)
    ax.set_ylabel(f"AUROC (mean ± SD, {len(d['runs'])} seeds)")
    ax.legend(handles=[Line2D([], [], **SEED_HANDLE), Line2D([], [], **CHANCE_HANDLE)],
              labels=["seed", CHANCE_LABEL], loc="upper right")
    return fig


@matplotlib.rc_context(STYLE)
def plot_rq2(d: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    width = 0.26
    x = list(range(len(SOURCES)))
    for ax, metric, name in ((axes[0], "roc_auc", "AUROC"), (axes[1], "pr_auc", "PR-AUC")):
        for i, exp in enumerate(EXPERIMENTS):
            means, sds = _bar_stats(d[metric][exp])
            xs = [xi + (i - 1) * width for xi in x]
            ax.bar(xs, means, yerr=sds, width=width, color=COLOURS[exp], label=exp, **BAR_KW)
            _seed_dots(ax, xs, d[metric][exp])
        if metric == "roc_auc":
            _chance(ax)
        else:
            ys = [d["prevalence"][s] for s in SOURCES]
            ax.hlines(ys, [xi - 1.6 * width for xi in x], [xi + 1.6 * width for xi in x], colors="black",
                      linestyles="--", linewidth=1.0, zorder=3, gid="prevalence", label="prevalence")
        # RAGTruth (x = 0) is the general source; the rest are clinical.
        ax.axvline(0.5, color="#bbbbbb", linewidth=0.8, zorder=0, gid="divider")
        for gx, text, ha in ((0.45, "general", "right"), (0.55, "clinical", "left")):
            ax.text(gx, 1.04, text, ha=ha, va="top", fontsize=7, color="#777777", gid="group_label")
        ax.set_xticks(x, _source_ticks(d))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(name)
        ax.yaxis.set_tick_params(labelleft=True)
        ax.set_title(f"{name} (mean ± SD across seeds)")
    handles, labels = axes[1].get_legend_handles_labels()
    handles += [Line2D([], [], **SEED_HANDLE), Line2D([], [], **CHANCE_HANDLE)]
    labels += ["seed", CHANCE_LABEL]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0))
    return fig


def _cost_note(who: str, cost: float) -> str:
    return f"{who}: ${fmt_cost(cost)} per 1k"


@matplotlib.rc_context(STYLE)
def plot_frontier(d: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, src in zip(axes, FRONTIER_STRATA):
        st = d["strata"][src]
        for p in st["points"]:
            lo, hi = p["auroc"] - (p["auroc_sd"] or 0), p["auroc"] + (p["auroc_sd"] or 0)
            if lo < FRONTIER_YLIM[0] or hi > FRONTIER_YLIM[1]:
                raise ValueError(f"{src} {p['label']}: AUROC {lo:.3f}-{hi:.3f} outside the axis {FRONTIER_YLIM}")
            hollow = p["tag"] != "t4"   # M2 points hollow so they read as a second machine at a glance
            ax.errorbar([p["plot_x"]], [p["auroc"]],
                        yerr=[p["auroc_sd"]] if p["auroc_sd"] is not None else None,
                        fmt=HARDWARE[p["tag"]][1], color=COLOURS[p["method"]], markersize=6,
                        markerfacecolor="white" if hollow else COLOURS[p["method"]],
                        markeredgewidth=1.2, elinewidth=0.8, label=p["label"], zorder=3)
        # Cost per 1,000 requests, written once next to the T4 G-family cluster and once next to T4 NLI.
        g_family = [p for p in st["points"] if p["latency_file"] == "g_t4"]
        top = max(p["auroc"] + (p["auroc_sd"] or 0) for p in g_family)
        g_cost = g_family[0]["cost_per_1000"]
        if g_cost is not None:
            ax.annotate(_cost_note("G, C, G+C", g_cost), xy=(g_family[0]["median_latency_s"], top), xytext=(-12, 5),
                        textcoords="offset points", ha="left", va="bottom", fontsize=7, gid="cost_g")
        nli = [p for p in st["points"] if p["latency_file"] == "nli_t4"]
        if nli and nli[0]["cost_per_1000"] is not None:
            ax.annotate(_cost_note("NLI", nli[0]["cost_per_1000"]), xy=(nli[0]["median_latency_s"], nli[0]["auroc"]),
                        xytext=(0, -8), textcoords="offset points", ha="center", va="top", fontsize=7,
                        gid="cost_nli")
        _chance(ax)
        ax.set_xscale("log")
        xs = [p["plot_x"] for p in st["points"]]
        ax.set_xlim(min(xs) / 3, max(xs) * 2)  # room left of the T4 cluster for its cost label
        ax.grid(True, axis="x", which="major")
        ax.set_xlabel("median latency per request (s, log scale)")
        ax.set_ylabel("AUROC")
        ax.yaxis.set_tick_params(labelleft=True)
        title = "PubMedQA (clean test)" if src == "ragbench_pubmedqa" else f"{DISPLAY[src]} (test)"
        ax.set_title(f"{title}, prevalence {st['prevalence']:.2f}")
    axes[0].set_ylim(*FRONTIER_YLIM)

    methods = list(dict.fromkeys(p["method"] for s in FRONTIER_STRATA for p in d["strata"][s]["points"]))
    handles = [Patch(facecolor=COLOURS[m], edgecolor="none", label=m) for m in methods]
    handles += [Line2D([], [], linestyle="none", marker=m, color="black",
                       markerfacecolor="white" if t != "t4" else "black", label=name)
                for t, (name, m) in HARDWARE.items()]
    fig.subplots_adjust(wspace=0.3)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, -0.04),
               handletextpad=0.4, columnspacing=1.0)

    return fig


# ---- second set: point ranges, forest, input lengths, G score distributions, latency boxes ---------------------

POINTRANGE_AUROC_FLOOR = 0.4
PRIMARY_BLOCK = "primary (pre-specified)"
FOREST_SOURCES = ["ragtruth", "ragbench_pubmedqa", "ragbench_covidqa", "medhallu"]
FOREST_COLOURS = {"G+C": COLOURS["G+C"], "NLI": COLOURS["NLI"], "Judge": COLOURS["Judge"], "C": COLOURS["C"]}
LENGTH_BIN = 32           # tokens per histogram bin
LENGTH_WINDOW = 1024      # the model's input window (configs/base.yaml max_length)
SCORE_BINS = [round(0.05 * i, 2) for i in range(21)]  # width 0.05 = the threshold grid step (src.metrics.best_threshold)
G_SCORE_RUN = "run_seed43_20261121_000845"
LABEL_COLOURS = {"faithful": "#56B4E9", "hallucinated": "#D55E00"}
BOX_ITEMS = [("G", "g_t4"), ("NLI", "nli_t4"), ("G", "g_m2-cpu"), ("NLI", "nli_m2-cpu"), ("Judge", "judge_m2-metal")]
LATENCY_SAMPLE = "sample_seed42.jsonl"


def _test_name(src: str) -> str:
    return "test" if src == "ragtruth" else "clean test"


def _read_jsonl(path: str) -> list[dict]:
    from utils.io import read_jsonl
    return read_jsonl(path)


@matplotlib.rc_context(STYLE)
def plot_rq2_pointrange(d: dict):
    """G, C, G+C per source: mean (marker), +/- SD (line) and each seed (dot); AUROC on top, PR-AUC below."""
    for e in EXPERIMENTS:
        for s in SOURCES:
            sp = spread(d["roc_auc"][e][s])
            low = min(d["roc_auc"][e][s] + [sp["mean"] - (sp["std"] or 0)])
            if low < POINTRANGE_AUROC_FLOOR:
                raise ValueError(f"{e} {s}: AUROC {low:.3f} below the axis floor {POINTRANGE_AUROC_FLOOR}")
    fig, (ax_auc, ax_pr) = plt.subplots(2, 1, figsize=(7.0, 4.8), sharex=True)
    width = 0.22
    x = list(range(len(SOURCES)))
    for ax, metric in ((ax_auc, "roc_auc"), (ax_pr, "pr_auc")):
        for i, exp in enumerate(EXPERIMENTS):
            xs = [xi + (i - 1) * width for xi in x]
            means, sds = _bar_stats(d[metric][exp])
            ax.errorbar(xs, means, yerr=sds, fmt="o", color=COLOURS[exp], markersize=3.5, elinewidth=1.6, capsize=0,
                        label=exp, zorder=3)
            _seed_dots(ax, xs, d[metric][exp])
        ax.axvline(0.5, color="#bbbbbb", linewidth=0.8, zorder=0, gid="divider")
        for gx, text, ha in ((0.45, "general", "right"), (0.55, "clinical", "left")):
            ax.text(gx, 0.97, text, ha=ha, va="top", fontsize=7, color="#777777", gid="group_label",
                    transform=ax.get_xaxis_transform())
        ax.grid(True, axis="y")
    _chance(ax_auc)
    ys = [d["prevalence"][s] for s in SOURCES]
    ax_pr.hlines(ys, [xi - 1.6 * width for xi in x], [xi + 1.6 * width for xi in x], colors="black",
                 linestyles="--", linewidth=1.0, zorder=2, gid="prevalence", label="prevalence")
    ax_auc.set_ylim(POINTRANGE_AUROC_FLOOR, 1.02)
    ax_pr.set_ylim(0, 1.05)
    ax_auc.set_ylabel("AUROC (mean ± SD)")
    ax_pr.set_ylabel("PR-AUC (mean ± SD)")
    ax_pr.set_xticks(x, _source_ticks(d))
    handles, labels = ax_auc.get_legend_handles_labels()
    handles += [Line2D([], [], **SEED_HANDLE), Line2D([], [], **CHANCE_HANDLE),
                Line2D([], [], color="black", linestyle="--", linewidth=1.0)]
    labels += ["seed", CHANCE_LABEL, "prevalence"]
    fig.subplots_adjust(top=0.9, hspace=0.12)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.9))
    return fig


def load_forest(paired_json: str, judge_metrics: str) -> dict:
    """Rows of the forest plot: the pre-specified primary cells of the paired bootstrap, then Judge - G+C per source
    on the 405 judge rows. Each row: block, comparison, source, point / lo / hi of the seed-averaged AUROC
    difference (other minus reference), n."""
    pb, jm = _load(paired_json), _load(judge_metrics)
    rows = []
    for comp, src, metric in _get(pb, ["primary"], paired_json):
        if metric != "roc_auc":
            raise ValueError(f"{paired_json}: primary cell {comp} {src} is {metric}, the forest plot shows AUROC")
        cells = [c for c in _get(pb, ["sources", src, "comparisons"], paired_json) if c.get("name") == comp]
        if len(cells) != 1:
            raise ValueError(f"{paired_json}: expected one {comp!r} comparison for {src}")
        diff = _get(cells[0], ["summary", "seed_averaged", "roc_auc", "diff"], f"{paired_json} {src} {comp}")
        rows.append({"block": PRIMARY_BLOCK, "comparison": comp, "source": src, "point": diff["point"],
                     "lo": diff["lo"], "hi": diff["hi"], "n": _get(pb, ["sources", src, "n"], paired_json)})
    for src in FOREST_SOURCES:
        cells = [c for c in _get(jm, ["bootstrap", "sources", src, "comparisons"], judge_metrics)
                 if c.get("name") == JUDGE_CI_COMPARISON]
        if len(cells) != 1:
            raise ValueError(f"{judge_metrics}: expected one {JUDGE_CI_COMPARISON!r} comparison for {src}")
        diff = _get(cells[0], ["summary", "seed_averaged", "roc_auc", "diff"], f"{judge_metrics} {src}")
        rows.append({"block": "secondary (405 rows)", "comparison": JUDGE_CI_COMPARISON, "source": src,
                     "point": diff["point"], "lo": diff["lo"], "hi": diff["hi"],
                     "n": _get(jm, ["bootstrap", "sources", src, "n"], judge_metrics)})
    return {"rows": rows, "inputs": [paired_json, judge_metrics]}


@matplotlib.rc_context(STYLE)
def plot_forest(d: dict):
    rows = d["rows"]
    blocks = list(dict.fromkeys(r["block"] for r in rows))
    ys, y, block_top = [], 0.0, {}
    for b in blocks:                      # top to bottom: each block, then a gap of one row for the next label
        y -= 1.0
        block_top[b] = y + 0.55
        for r in rows:
            if r["block"] == b:
                ys.append(y)
                y -= 1.0
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * (len(rows) + 2 * len(blocks)) + 0.9))
    for r, yy in zip(rows, ys):
        other = r["comparison"].split(" - ")[0]
        ax.errorbar([r["point"]], [yy], xerr=[[r["point"] - r["lo"]], [r["hi"] - r["point"]]], fmt="o",
                    color=FOREST_COLOURS.get(other, "black"), markersize=5, elinewidth=1.4, capsize=3,
                    label=r["block"], zorder=3)
    ax.axvline(0, color="#555555", linewidth=0.8, linestyle="-", zorder=1, gid="zero")
    ax.set_yticks(ys, [f"{r['comparison']} · {DISPLAY[r['source']]} ({_test_name(r['source'])}, n={r['n']})"
                       for r in rows])
    for b in blocks:
        ax.text(0.0, block_top[b], b, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=8, fontweight="bold", gid="block_label")
    ax.set_ylim(min(ys) - 0.7, max(block_top.values()) + 0.6)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("AUROC difference (first minus second method in each label)\npoint and 95% paired cluster-bootstrap CI")
    return fig


def load_lengths(path: str) -> dict:
    """Train-split encoded lengths per dataset from the per-row file, with n, mean + 2 SD (sample SD), p95 and the
    % of rows over the window (the definitions of scripts/analysis/input_lengths.py)."""
    recs = _read_jsonl(path)
    out = {"inputs": [path], "datasets": {}}
    for ds in ("general", "clinical"):
        train = [r for r in recs if r["dataset"] == ds and r["split"] == "train"]
        L = np.array([r["total"] for r in train], dtype=float)
        if len(L) < 2:
            raise ValueError(f"{path}: fewer than 2 {ds} train rows")
        by_source = {s: np.array([r["total"] for r in train if r["source"] == s], dtype=float)
                     for s in sorted({r["source"] for r in train})}
        out["datasets"][ds] = {"totals": L, "by_source": by_source, "n": int(len(L)),
                               "n_by_source": {s: int(len(v)) for s, v in by_source.items()},
                               "mean_2sd": float(L.mean() + 2 * L.std(ddof=1)), "p95": float(np.percentile(L, 95)),
                               "pct_over_window": float((L > LENGTH_WINDOW).mean() * 100)}
    return out


LENGTH_SPLIT_BY_SOURCE = {"general": {"halueval": ("HaluEval", "#56B4E9"), "ragtruth": ("RAGTruth", COLOURS["G"])}}
LENGTH_TITLES = {"general": "General train (RAGTruth + HaluEval)", "clinical": "Clinical train (PubMedQA, CovidQA, MedHallu)"}



@matplotlib.rc_context(STYLE)
def plot_input_lengths(d: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    top = max(v["totals"].max() for v in d["datasets"].values())
    edges = np.arange(0, (int(top) // LENGTH_BIN + 2) * LENGTH_BIN, LENGTH_BIN)
    for ax, (ds, colour) in zip(axes, (("general", COLOURS["G"]), ("clinical", COLOURS["C"]))):
        v = d["datasets"][ds]
        split = LENGTH_SPLIT_BY_SOURCE.get(ds)
        if split:  # one step line per source; the lines below are over all of the panel's rows
            for src, (name, c) in split.items():
                counts = np.histogram(v["by_source"][src], bins=edges)[0]
                ax.stairs(counts, edges, color=c, linewidth=1.0, gid=f"hist {src}",
                          label=f"{name} (n={len(v['by_source'][src]):,})")
        else:
            counts = np.histogram(v["totals"], bins=edges)[0]
            ax.stairs(counts, edges, color=colour, linewidth=1.0, gid="hist")
        ax.axvline(LENGTH_WINDOW, color="black", linewidth=1.0, gid="window", label=f"{LENGTH_WINDOW:,}-token window")
        ax.axvline(v["mean_2sd"], color="#555555", linestyle="--", linewidth=1.0, gid="mean2sd",
                   label=f"mean + 2 SD = {v['mean_2sd']:,.0f}")
        ax.axvline(v["p95"], color="#555555", linestyle=":", linewidth=1.2, gid="p95", label=f"p95 = {v['p95']:,.0f}")
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)
        ax.set_title(f"{LENGTH_TITLES[ds]}\nn={v['n']:,}; {v['pct_over_window']:.1f}% over {LENGTH_WINDOW:,} tokens")
        ax.set_xlabel("encoded input length (tokens, untruncated)")
        ax.legend(loc="upper right")
        ax.yaxis.set_tick_params(labelleft=True)
    axes[0].set_ylabel(f"rows per {LENGTH_BIN}-token bin (log scale)")
    return fig


def load_g_scores(runs_root: str, rq1_root: str, g_run: str, clean_test: str) -> dict:
    """One G run's predicted probabilities and labels on RAGTruth test (runs/<run>/predictions.jsonl) and on each
    clean clinical test source (results/rq1/<run>/predictions.jsonl test_full, clean rows by row key), with the
    run's RAGTruth-validation and clinical-validation thresholds (results/rq1/<run>/metrics.json)."""
    from src.rq1 import derive_clean_predictions
    rt_path = os.path.join(runs_root, g_run, "predictions.jsonl")
    full_path = os.path.join(rq1_root, g_run, "predictions.jsonl")
    met_path = os.path.join(rq1_root, g_run, "metrics.json")
    snap_path = os.path.join(runs_root, g_run, "config_snapshot.json")
    thr = _get(_load(met_path), ["thresholds"], met_path)
    by_src = {"ragtruth": [p for p in _read_jsonl(rt_path) if p["split"] == "test" and p["source"] == "ragtruth"]}
    full = [p for p in _read_jsonl(full_path) if p["split"] == "test_full"]
    clean = derive_clean_predictions(full, _read_jsonl(clean_test))
    by_src.update({s: [p for p in clean if p["source"] == s] for s in CLINICAL})
    panels = {}
    for s, preds in by_src.items():
        labels = [int(p["label"]) for p in preds]
        if set(labels) != {0, 1}:
            raise ValueError(f"{g_run} {s}: both labels are needed for the score histograms")
        panels[s] = {"probs": [float(p["prob"]) for p in preds], "labels": labels}
        if s != "ragtruth":
            c = _get(thr, ["clinical_val", s], met_path)
            panels[s].update(thr_clinical_val=c["threshold"], tuned_on=c.get("tuned_on", [s]))
    return {"run": g_run, "seed": _load(snap_path).get("seed"), "thr_ragtruth_val": _get(thr, ["ragtruth_val"], met_path),
            "panels": panels, "inputs": [rt_path, full_path, met_path, snap_path, clean_test]}


@matplotlib.rc_context(STYLE)
def plot_g_scores(d: dict):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8), sharex=True)
    for ax, src in zip(axes.flat, SOURCES):
        p = d["panels"][src]
        n_pos = sum(p["labels"])
        for label, name in ((0, "faithful"), (1, "hallucinated")):
            probs = [x for x, y in zip(p["probs"], p["labels"]) if y == label]
            dens = np.histogram(probs, bins=SCORE_BINS, density=True)[0]
            ax.stairs(dens, SCORE_BINS, fill=False, linewidth=1.4, color=LABEL_COLOURS[name], gid=name)
        ax.axvline(d["thr_ragtruth_val"], color="black", linestyle="--", linewidth=1.0, gid="thr_ragtruth_val")
        line2 = f"{n_pos} hallucinated, {len(p['labels']) - n_pos} faithful"
        if src != "ragtruth":
            ax.axvline(p["thr_clinical_val"], color=COLOURS["G+C"], linestyle=":", linewidth=1.6, gid="thr_clinical_val")
            tuned = " + ".join(DISPLAY.get(t, t) for t in p["tuned_on"])
            line2 += f"\nclinical-val threshold {p['thr_clinical_val']:.2f} ({tuned} val)"
        ax.set_title(f"{DISPLAY[src]} ({_test_name(src)}), n={len(p['labels'])}\n{line2}", fontsize=8)
        ax.set_xlim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel(f"predicted probability (G, seed {d['seed']})")
    for ax in axes[:, 0]:
        ax.set_ylabel("density")
    handles = [Line2D([], [], color=LABEL_COLOURS["faithful"], linewidth=1.4, label="faithful"),
               Line2D([], [], color=LABEL_COLOURS["hallucinated"], linewidth=1.4, label="hallucinated"),
               Line2D([], [], color="black", linestyle="--", linewidth=1.0,
                      label=f"RAGTruth-val threshold ({d['thr_ragtruth_val']:.2f})"),
               Line2D([], [], color=COLOURS["G+C"], linestyle=":", linewidth=1.6,
                      label="clinical-val threshold (value in each title)")]
    fig.subplots_adjust(top=0.84, hspace=0.55, wspace=0.18)
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.93))
    return fig


def load_latency_requests(latency_dir: str, judge_metrics: str) -> dict:
    """Per-request seconds per method and hardware: *_requests.jsonl for G and NLI, the judge's client_seconds on
    the latency-sample rows (as scripts/report_judge.py times it). Each median must equal its latency JSON's pooled
    median (ValueError otherwise)."""
    sample_path = os.path.join(latency_dir, LATENCY_SAMPLE)
    keys = {r["row_key"] for r in _read_jsonl(sample_path) if "row_key" in r}
    judge_preds = os.path.join(os.path.dirname(judge_metrics), "predictions_main.jsonl")
    items, inputs = [], [sample_path]
    for method, stem in BOX_ITEMS:
        jpath = os.path.join(latency_dir, stem + ".json")
        lat = _load(jpath)
        if method == "Judge":
            recs = [r for r in _read_jsonl(judge_preds) if "row_key" in r and r.get("pass", "main") == "main"]
            secs = [float(r["client_seconds"]) for r in recs if r["row_key"] in keys]
            src_path = judge_preds
        else:
            src_path = os.path.join(latency_dir, f"{stem}_requests.jsonl")
            secs = [float(r["seconds"]) for r in _read_jsonl(src_path)]
        med_json = _get(lat, ["summary", "pooled", "median_s"], jpath)
        if not np.isclose(np.median(secs), med_json, rtol=1e-9, atol=0):
            raise ValueError(f"{stem}: median of the per-request times {np.median(secs)} != {jpath} {med_json}")
        items.append({"method": method, "stem": stem, "hardware": HARDWARE[lat["tag"]][0], "seconds": secs,
                      "median_s": med_json})
        inputs += [jpath, src_path]
    return {"items": items, "inputs": sorted(set(inputs))}


@matplotlib.rc_context(STYLE)
def plot_latency_box(d: dict):
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    data = [it["seconds"] for it in d["items"]]
    bp = ax.boxplot(data, whis=1.5, patch_artist=True, widths=0.55,
                    tick_labels=[f"{it['method']}\n{it['hardware']}" for it in d["items"]],
                    medianprops={"color": "black", "linewidth": 1.2},
                    flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": "none", "markeredgewidth": 0.6})
    for patch, med, it in zip(bp["boxes"], bp["medians"], d["items"]):
        patch.set_facecolor(COLOURS[it["method"]])
        patch.set_alpha(0.55)
        med.set_gid(f"median {it['stem']}")
    ax.set_yscale("log")
    ax.set_ylabel("seconds per request (log)\nwhiskers 1.5 × IQR; circles outliers")
    ax.grid(True, axis="y", which="major")
    return fig


# ---- output ---------------------------------------------------------------------------------------------------

@matplotlib.rc_context(STYLE)
def save(fig, out_dir: str, name: str) -> list[str]:
    """<name>.pdf and <name>.png (DPI) with fixed metadata, so the same inputs give the same files."""
    os.makedirs(out_dir, exist_ok=True)
    paths = [os.path.join(out_dir, f"{name}.pdf"), os.path.join(out_dir, f"{name}.png")]
    fig.savefig(paths[0], metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(paths[1], dpi=DPI)
    plt.close(fig)
    return paths


def _rq_values(d: dict, metric: str) -> dict:
    return {s: dict(spread(d[s]), values=d[s]) for s in SOURCES} if metric == "rq1" else {
        e: {s: dict(spread(d[e][s]), values=d[e][s]) for s in SOURCES} for e in EXPERIMENTS}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--rq1-root", default="results/rq1")
    p.add_argument("--rq2-root", default="results/rq2")
    p.add_argument("--judge-metrics", default="results/judge/qwen2.5-14b/metrics.json")
    p.add_argument("--latency-dir", default="results/latency")
    p.add_argument("--paired-bootstrap", default="results/paired_bootstrap.json")
    p.add_argument("--lengths", default="results/analysis_2026-12-02/input_lengths.jsonl.gz")
    p.add_argument("--g-run", default=G_SCORE_RUN, help="G run folder for g_score_distributions")
    p.add_argument("--clean-test", default="data/clinical/test.jsonl")
    p.add_argument("--out", default="results/figures")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    git = git_state()  # read once, before writing anything (see src/train.py:git_state)

    rq1 = load_rq1(args.runs_root, args.rq1_root)
    rq2 = load_rq2(args.rq2_root)
    fr = load_frontier(args.judge_metrics, args.latency_dir)
    forest = load_forest(args.paired_bootstrap, args.judge_metrics)
    lengths = load_lengths(args.lengths)
    gs = load_g_scores(args.runs_root, args.rq1_root, args.g_run, args.clean_test)
    lat = load_latency_requests(args.latency_dir, args.judge_metrics)

    written = []
    written += save(plot_rq1(rq1), args.out, "rq1_transfer_auroc")
    written += save(plot_rq2(rq2), args.out, "rq2_adaptation")
    written += save(plot_frontier(fr), args.out, "rq3_frontier")
    written += save(plot_rq2_pointrange(rq2), args.out, "rq2_pointrange")
    written += save(plot_forest(forest), args.out, "paired_forest")
    written += save(plot_input_lengths(lengths), args.out, "input_lengths")
    written += save(plot_g_scores(gs), args.out, "g_score_distributions")
    written += save(plot_latency_box(lat), args.out, "latency_box")

    inputs = sorted(set(rq1["inputs"] + rq2["inputs"] + fr["inputs"] + forest["inputs"] + lengths["inputs"]
                        + gs["inputs"] + lat["inputs"]))
    manifest = {
        **git,
        "command": "python -m scripts.make_figures " + " ".join(argv if argv is not None else sys.argv[1:]),
        "sd": "sample SD (n - 1) across seeds, src.rq1.spread",
        "inputs": {p: _sha1(p) for p in inputs},
        "figures": {
            "rq1_transfer_auroc": {"runs": rq1["runs"], "seeds": rq1["seeds"], "n": rq1["n"],
                                   "roc_auc": _rq_values(rq1["auroc"], "rq1")},
            "rq2_adaptation": {"runs": rq2["runs"], "n": rq2["n"], "n_pos": rq2["n_pos"],
                               "prevalence": rq2["prevalence"],
                               "roc_auc": _rq_values(rq2["roc_auc"], "rq2"),
                               "pr_auc": _rq_values(rq2["pr_auc"], "rq2")},
            "rq3_frontier": fr["strata"],
            "rq2_pointrange": {"runs": rq2["runs"], "prevalence": rq2["prevalence"],
                               "roc_auc": _rq_values(rq2["roc_auc"], "rq2"), "pr_auc": _rq_values(rq2["pr_auc"], "rq2"),
                               "auroc_axis_floor": POINTRANGE_AUROC_FLOOR},
            "paired_forest": forest["rows"],
            "input_lengths": {"window": LENGTH_WINDOW, "bin": LENGTH_BIN, "split": "train",
                              **{ds: {k: v for k, v in s.items() if k not in ("totals", "by_source")}
                                 for ds, s in lengths["datasets"].items()}},
            "g_score_distributions": {
                "run": gs["run"], "seed": gs["seed"], "thr_ragtruth_val": gs["thr_ragtruth_val"], "bins": SCORE_BINS,
                **{s: {"n": len(p["labels"]), "n_pos": sum(p["labels"]),
                       "thr_clinical_val": p.get("thr_clinical_val"), "tuned_on": p.get("tuned_on"),
                       **{name: [float(v) for v in np.histogram([x for x, y in zip(p["probs"], p["labels"]) if y == lab],
                                                                 bins=SCORE_BINS, density=True)[0]]
                          for lab, name in ((0, "faithful_density"), (1, "hallucinated_density"))}}
                   for s, p in gs["panels"].items()}},
            "latency_box": {"whiskers": "1.5 x IQR (matplotlib boxplot whis=1.5)",
                            "boxes": [{"method": it["method"], "file": it["stem"], "hardware": it["hardware"],
                                       "n": len(it["seconds"]), "median_s": it["median_s"],
                                       "q1_s": float(np.percentile(it["seconds"], 25)),
                                       "q3_s": float(np.percentile(it["seconds"], 75))} for it in lat["items"]]},
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("wrote " + ", ".join(written + [os.path.join(args.out, "manifest.json")]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
