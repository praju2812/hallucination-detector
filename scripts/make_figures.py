"""Dissertation figures from the committed results files (plumbing; no metric is computed or typed here).

Every plotted number is read from a results JSON; mean and SD across seeds use src.rq1.spread (sample SD, n - 1,
decision D5), so the figures agree with results/rq2.md and results/judge.md.

    rq1_transfer_auroc   G's AUROC: RAGTruth test (runs/<G run>/metrics.json) and the three clean clinical test
                         sources (results/rq1/<G run>.json, test_clean). Mean +/- SD across seeds.
    rq2_adaptation       G, C, G+C per source: AUROC panel and PR-AUC panel (each source's prevalence marked).
                         Clean clinical test (results/rq2/<run>.json "test") plus RAGTruth ("general").
    rq3_frontier         On the judge rows (results/judge/<model>/metrics.json strata): AUROC against median
                         latency per request (results/latency/*.json, per-source median, batch 1), log x.
                         Two panels: clean PubMedQA, RAGTruth. Marker shape = hardware; one shared legend; cost
                         per 1,000 requests annotated at the T4 points the latency files price. G, C and G+C share
                         G's T4 latency and are dodged on the plot only (DODGE); the manifest keeps the measured
                         latency. Footnote: the judge's paired interval against G+C (judge metrics bootstrap).
    rq1 and rq2 bars also show each seed as a dot.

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
DODGE = {"G": 1 / 1.15, "C": 1.0, "G+C": 1.15}
FRONTIER_YLIM = (0.25, 1.0)
JUDGE_CI_COMPARISON = "Judge - G+C"  # footnote: width of the judge's paired interval against G+C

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
    """Cost per 1,000 requests in USD, 3 significant figures."""
    return f"{cost:.3g}"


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


def _footnote(fig, y: float, text: str):
    fig.text(0.5, y, text, ha="center", va="top", fontsize=7, gid="footnote")


BAR_NOTE = "Bars: mean across seeds; error bars: SD; dots: individual seeds. Dotted line: AUROC 0.5 (chance)."


@matplotlib.rc_context(STYLE)
def plot_rq1(d: dict):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    means, sds = _bar_stats(d["auroc"])
    x = list(range(len(SOURCES)))
    ax.bar(x, means, yerr=sds, width=0.6, color=COLOURS["G"], label="G", **BAR_KW)
    _seed_dots(ax, x, d["auroc"])
    _chance(ax)
    ax.set_xticks(x, [f"{DISPLAY[s]}\n{'test' if s == 'ragtruth' else 'clean test'}\nn={d['n'][s]}"
                      for s in SOURCES])
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC")
    _footnote(fig, -0.16, f"G, {len(d['runs'])} seeds. {BAR_NOTE}".replace(" Dotted", "\nDotted"))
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
        ax.set_xticks(x, [f"{DISPLAY[s]}\nn={d['n'][s]}" for s in SOURCES])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(name)
        ax.yaxis.set_tick_params(labelleft=True)
        ax.set_title(f"{name} (mean ± SD across seeds)")
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=3, color="black"))
    labels.append("seed")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0))
    _footnote(fig, -0.07, f"Clinical sources: clean test; RAGTruth: test. {BAR_NOTE}\n"
              "Dashed line: prevalence (PR-AUC of a random scorer).")
    return fig


def _cost_note(cost: float) -> str:
    return f"${fmt_cost(cost)} per 1k"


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
            ax.annotate(_cost_note(g_cost), xy=(g_family[0]["median_latency_s"], top), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, gid="cost_g")
        nli = [p for p in st["points"] if p["latency_file"] == "nli_t4"]
        if nli and nli[0]["cost_per_1000"] is not None:
            ax.annotate(_cost_note(nli[0]["cost_per_1000"]), xy=(nli[0]["median_latency_s"], nli[0]["auroc"]),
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

    ns = {d["strata"][s]["n"] for s in FRONTIER_STRATA}
    rows = (f"{ns.pop()} rows per panel" if len(ns) == 1 else
            "rows per panel: " + ", ".join(f"{DISPLAY[s]} {d['strata'][s]['n']}" for s in FRONTIER_STRATA))
    ci = " and ".join(f"±{d['strata'][s]['judge_vs_gc_auroc_ci']['half_width']:.2f} ({DISPLAY[s]})"
                      for s in FRONTIER_STRATA)
    _footnote(fig, -0.14,
              f"{rows}. G, C and G+C share G's T4 latency (same architecture) and are offset horizontally for "
              "visibility only.\n"
              f"Paired 95% intervals for the judge against G+C (AUROC difference) span {ci} (results/judge.md).\n"
              "Error bars: SD across seeds. Cost per 1,000 requests at the AWS on-demand T4 price; "
              "M2 runs are not priced.")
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
    p.add_argument("--out", default="results/figures")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    git = git_state()  # read once, before writing anything (see src/train.py:git_state)

    rq1 = load_rq1(args.runs_root, args.rq1_root)
    rq2 = load_rq2(args.rq2_root)
    fr = load_frontier(args.judge_metrics, args.latency_dir)

    written = []
    written += save(plot_rq1(rq1), args.out, "rq1_transfer_auroc")
    written += save(plot_rq2(rq2), args.out, "rq2_adaptation")
    written += save(plot_frontier(fr), args.out, "rq3_frontier")

    inputs = sorted(set(rq1["inputs"] + rq2["inputs"] + fr["inputs"]))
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
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("wrote " + ", ".join(written + [os.path.join(args.out, "manifest.json")]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
