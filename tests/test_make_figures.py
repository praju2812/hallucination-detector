"""Dissertation figures (scripts/make_figures.py): files are written, and what is DRAWN equals the results JSONs.

Toy tree in tmp_path, in the shapes the real pipeline writes:
    runs/<run>/{config_snapshot,metrics}.json         (src/train.py; G's RAGTruth test metrics)
    results/rq1/<run>.json                             (scripts/report_rq1.py; test_clean per clinical source)
    results/rq2/<run>.json                             (scripts/report_rq2.py; test = clean clinical, general.ragtruth)
    results/judge/<model>/metrics.json                 (scripts/report_judge.py; strata on the 405 judge rows)
    results/latency/<method>_<tag>.json                (scripts/measure_latency.py)
Expected values are recomputed here with `statistics` (sample SD), not with the script's own helpers, and read
back from the matplotlib artists, so a plotting bug cannot hide behind a correct data dict.
The last test does the same against the committed results files (skipped when they are absent).

Run: python -m pytest tests/test_make_figures.py
"""

import json
import os
import statistics

import pytest

pytest.importorskip("matplotlib")  # figures-only dependency (requirements-figures.txt)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.container import BarContainer, ErrorbarContainer  # noqa: E402

from scripts import make_figures as mf  # noqa: E402

CLIN = ["ragbench_pubmedqa", "ragbench_covidqa", "medhallu"]
SOURCES = ["ragtruth"] + CLIN
SHA = "001a0cf245be82a6d0290cbbc33933f8b1d74415"

G_RUNS = {42: "run_seed42_g", 43: "run_seed43_g", 44: "run_seed44_g"}
C_RUNS = {42: "run_seed42_c", 43: "run_seed43_c"}
GC_RUNS = {42: "run_seed42_gc", 43: "run_seed43_gc", 44: "run_seed44_gc"}
EXP_RUNS = {"G": G_RUNS, "C": C_RUNS, "G+C": GC_RUNS}

PREV = {"ragtruth": (364, 1800), "ragbench_pubmedqa": (148, 522), "ragbench_covidqa": (20, 105),
        "medhallu": (999, 1998)}


def _auroc(exp, src, seed):
    """Distinct, deterministic toy values per (experiment, source, seed)."""
    e = {"G": 0.60, "C": 0.55, "G+C": 0.70}[exp]
    return round(e + 0.03 * SOURCES.index(src) + 0.011 * (seed - 42) ** 2, 6)


def _prauc(exp, src, seed):
    return round(_auroc(exp, src, seed) - 0.25, 6)


def _cell(exp, src, seed, prevalence=None):
    n_pos, n = PREV[src]
    return {"pr_auc": _prauc(exp, src, seed), "roc_auc": _auroc(exp, src, seed), "f1": 0.5, "threshold": 0.2,
            "prevalence": n_pos / n if prevalence is None else prevalence, "n": n, "n_pos": n_pos}


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


# Frontier toy values: AUROC per (stratum, method); latency per (file, stratum); cost per (file, stratum).
STRATA = ["ragbench_pubmedqa", "ragtruth"]
FR_AUC = {"ragbench_pubmedqa": {"judge": 0.73, "nli": 0.59, "g": (0.62, 0.016), "c": (0.70, 0.063),
                                "gc": (0.725, 0.021)},
          "ragtruth": {"judge": 0.776, "nli": 0.71, "g": (0.82, 0.0098), "c": (0.56, 0.04), "gc": (0.83, 0.01)}}
LAT = {"g_t4": {"ragbench_pubmedqa": 0.057, "ragtruth": 0.051},
       "g_m2-cpu": {"ragbench_pubmedqa": 0.236, "ragtruth": 0.191},
       "nli_t4": {"ragbench_pubmedqa": 0.807, "ragtruth": 0.598},
       "nli_m2-cpu": {"ragbench_pubmedqa": 2.77, "ragtruth": 2.22},
       "judge_m2-metal": {"ragbench_pubmedqa": 10.76, "ragtruth": 8.85}}
COST = {"g_t4": {"ragbench_pubmedqa": 0.0104, "ragtruth": 0.00924},
        "nli_t4": {"ragbench_pubmedqa": 0.161, "ragtruth": 0.182}}
JGC_CI = {"ragbench_pubmedqa": {"point": 0.007, "lo": -0.11, "hi": 0.13},  # half-widths .12, .16
          "ragtruth": {"point": -0.035, "lo": -0.20, "hi": 0.12},
          "ragbench_covidqa": {"point": 0.18, "lo": 0.05, "hi": 0.31},
          "medhallu": {"point": -0.05, "lo": -0.09, "hi": -0.01}}
JUDGE_N = {"ragtruth": 100, "ragbench_pubmedqa": 100, "ragbench_covidqa": 105, "medhallu": 100}
HW = {"t4": {"device": "cuda", "gpu": "Tesla T4", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz"},
      "m2-cpu": {"device": "cpu", "gpu": None, "cpu_model": "Apple M2"},
      "m2-metal": {"device": "ollama-metal", "gpu": None, "cpu_model": "Apple M2"}}


def build_tree(root, *, rq2_prev_override=None, latency_sha=None, drop_rq1_source=None, bad_median=False):
    """Write the toy results tree under root; returns the kwargs main()/loaders take."""
    runs, rq1, rq2 = (os.path.join(root, d) for d in ("runs", "results/rq1", "results/rq2"))
    for exp, by_seed in EXP_RUNS.items():
        for seed, run in by_seed.items():
            _write(os.path.join(runs, run, "config_snapshot.json"), {"experiment": exp, "seed": seed})
            _write(os.path.join(runs, run, "metrics.json"),
                   {"seed": seed, "per_source": {"ragtruth": _cell(exp, "ragtruth", seed)}})
            test = {s: _cell(exp, s, seed) for s in CLIN}
            if rq2_prev_override and (exp, seed) == rq2_prev_override[0]:
                test[rq2_prev_override[1]]["prevalence"] = 0.123
            _write(os.path.join(rq2, run + ".json"),
                   {"seed": seed, "experiment": exp, "run": run, "test": test,
                    "test_full": {s: _cell(exp, s, seed, prevalence=0.3) for s in CLIN},
                    "general": {"ragtruth": _cell(exp, "ragtruth", seed),
                                "halueval": dict(_cell(exp, "ragtruth", seed), prevalence=0.5)}})
            if exp == "G":
                clean = {s: _cell(exp, s, seed) for s in CLIN if s != drop_rq1_source or seed != 43}
                _write(os.path.join(rq1, run + ".json"),
                       {"seed": seed, "experiment": "G", "run": run,
                        "test": {s: _cell(exp, s, seed, prevalence=0.3) for s in CLIN}, "test_clean": clean})
    os.makedirs(os.path.join(rq2, G_RUNS[42]), exist_ok=True)  # per-run detail dirs sit beside the .json files

    strata = {}
    for src in STRATA:
        n_pos, n = {"ragbench_pubmedqa": (27, 100), "ragtruth": (16, 100)}[src]
        a = FR_AUC[src]
        strata[src] = {"n": n, "n_pos": n_pos, "prevalence": n_pos / n,
                       "judge": {"roc_auc": a["judge"], "pr_auc": 0.4}, "nli": {"roc_auc": a["nli"], "pr_auc": 0.3}}
        for key in ("g", "c", "gc"):
            strata[src][key] = {"per_seed": {}, "spread": {"roc_auc": {"mean": a[key][0], "std": a[key][1],
                                                                       "min": 0, "max": 1}}}
    boot = {"sources": {src: {"n": JUDGE_N[src], "comparisons": [
        {"name": "Judge - G", "summary": {"seed_averaged": {"roc_auc": {"diff": {"point": 0, "lo": -0.5, "hi": 0.5}}}}},
        {"name": "Judge - G+C", "summary": {"seed_averaged": {"roc_auc": {"diff": dict(JGC_CI[src])}}}},
    ]} for src in SOURCES}}
    judge = os.path.join(root, "results/judge/qwen2.5-14b/metrics.json")
    _write(judge, {"subset": {"sample_sha1": SHA, "n_rows": 405},
                   "runs": {"g": {r: {} for r in G_RUNS.values()}},
                   "strata": strata, "bootstrap": boot})

    lat_dir = os.path.join(root, "results/latency")
    for name, per in LAT.items():
        method, tag = name.split("_", 1)
        cost = ({"per_source_cost_per_1000": COST[name], "cost_per_1000": 0.01} if name in COST else None)
        _write(os.path.join(lat_dir, name + ".json"),
               {"method": method, "tag": tag,
                "model_id": (G_RUNS[43] + "@abc1234") if method == "g" else "model@x",
                "hardware": HW[tag], "sample": {"sha1": latency_sha if latency_sha and name == "g_m2-cpu" else SHA},
                "summary": {"pooled": {"median_s": POOLED[name]},
                            "per_source": {s: {"n": 100, "median_s": v} for s, v in per.items()}},
                "cost": cost})
    paths = {"runs_root": runs, "rq1_root": rq1, "rq2_root": rq2, "judge_metrics": judge, "latency_dir": lat_dir}
    return {**paths, **build_extra(root, paths, bad_median=bad_median)}


def _argv(paths, out):
    return ["--runs-root", paths["runs_root"], "--rq1-root", paths["rq1_root"], "--rq2-root", paths["rq2_root"],
            "--judge-metrics", paths["judge_metrics"], "--latency-dir", paths["latency_dir"],
            "--paired-bootstrap", paths["paired_bootstrap"], "--lengths", paths["lengths"],
            "--g-run", paths["g_run"], "--clean-test", paths["clean_test"], "--out", out]


# ---- toy inputs for the second set of figures ------------------------------------------------------------

# Paired bootstrap: the four primary cells (other - reference, AUROC) plus one non-primary cell that must not show.
PB = {("G+C - G", "ragbench_pubmedqa"): (0.1406, 0.0741, 0.2049), ("G+C - G", "ragtruth"): (0.0241, 0.0096, 0.0394),
      ("NLI - G", "ragbench_pubmedqa"): (0.0237, -0.0417, 0.0915), ("NLI - G", "ragtruth"): (-0.0424, -0.0804, -0.0022)}
PB_EXTRA = ("C - G", "ragbench_pubmedqa", (0.11, 0.05, 0.17))
PB_N = {"ragtruth": 1800, "ragbench_pubmedqa": 522, "ragbench_covidqa": 105, "medhallu": 1998}

# Per-row lengths: general and clinical train totals (plus rows of other splits that the figure must ignore).
LEN_TRAIN = {"general": [120, 150, 180, 300, 640, 900, 1100, 1500, 2300, 260],
             "clinical": [400, 450, 520, 610, 700, 820, 980, 1040, 555, 470, 390]}
LEN_OTHER = [("general", "test", 5000), ("clinical", "test_full", 4000)]


def _len_source(dataset, i):
    return ("halueval" if i % 2 else "ragtruth") if dataset == "general" else "medhallu"

# G seed 43 scores: (label, prob) per source on RAGTruth test and on the clinical test_full rows; even rows are clean.
def _probs(src, n=24):
    k = SOURCES.index(src)
    return [((i % 3 == 0) * 1, round(((i * 7 + k * 5) % 20) / 20 + 0.01, 4)) for i in range(n)]
THR = {"ragtruth_val": 0.35, "clinical_val": {s: {"threshold": 0.05 + 0.05 * (s == "medhallu"), "tuned_on": [s]}
                                              for s in CLIN}}

# Request timings: per latency file, five seconds values; pooled median = the middle value.
REQ = {"g_t4": [0.04, 0.05, 0.053, 0.06, 0.2], "nli_t4": [0.3, 0.35, 0.38, 0.5, 0.9],
       "g_m2-cpu": [0.15, 0.18, 0.19, 0.21, 0.3], "nli_m2-cpu": [1.0, 1.2, 1.4, 1.6, 2.5],
       "judge_m2-metal": [7.0, 8.5, 9.4, 10.0, 14.0]}
POOLED = {k: sorted(v)[2] for k, v in REQ.items()}


def build_extra(root, paths, bad_median=False):
    from src.rq1 import assign_row_keys
    from utils.io import write_jsonl

    pb_path = os.path.join(root, "results/paired_bootstrap.json")
    sources = {s: {"n": PB_N[s], "n_groups": PB_N[s] // 2, "comparisons": []} for s in SOURCES}
    for (name, src), (pt, lo, hi) in list(PB.items()) + [((PB_EXTRA[0], PB_EXTRA[1]), PB_EXTRA[2])]:
        sources[src]["comparisons"].append(
            {"name": name, "summary": {"seed_averaged": {"roc_auc": {"diff": {"point": pt, "lo": lo, "hi": hi}},
                                                          "pr_auc": {"diff": {"point": 9, "lo": 9, "hi": 9}}}}})
    _write(pb_path, {"primary": [[c, s, "roc_auc"] for (c, s) in PB], "sources": sources})

    len_path = os.path.join(root, "results/analysis_x/input_lengths.jsonl.gz")
    recs = [{"dataset": d, "split": "train", "idx": i, "source": _len_source(d, i), "task": "qa", "total": t}
            for d, ts in LEN_TRAIN.items() for i, t in enumerate(ts)]
    recs += [{"dataset": d, "split": sp, "idx": 0, "source": "s", "task": "qa", "total": t} for d, sp, t in LEN_OTHER]
    write_jsonl(recs, len_path)

    g_run = G_RUNS[43]
    rt = [{"split": "test", "idx": i, "source": "ragtruth", "label": y, "prob": p}
          for i, (y, p) in enumerate(_probs("ragtruth"))]
    rt += [{"split": "val", "idx": 0, "source": "ragtruth", "label": 1, "prob": 0.99},
           {"split": "test", "idx": 99, "source": "halueval", "label": 1, "prob": 0.99}]
    write_jsonl(rt, os.path.join(paths["runs_root"], g_run, "predictions.jsonl"))
    full_rows = [{"source": s, "group_id": f"{s}-g{i}", "answer": f"answer {i}", "label": y, "query": "q",
                  "context": "c"} for s in CLIN for i, (y, _) in enumerate(_probs(s))]
    keys = assign_row_keys(full_rows)
    probs = [p for s in CLIN for _, p in _probs(s)]
    full_preds = [{"split": "test_full", "idx": i, "source": r["source"], "label": r["label"], "prob": p, "row_key": k}
                  for i, (r, k, p) in enumerate(zip(full_rows, keys, probs))]
    full_preds.append({"split": "val", "idx": 0, "source": "medhallu", "label": 1, "prob": 0.99, "row_key": "v#0"})
    write_jsonl(full_preds, os.path.join(paths["rq1_root"], g_run, "predictions.jsonl"))
    _write(os.path.join(paths["rq1_root"], g_run, "metrics.json"), {"run": g_run, "thresholds": THR})
    clean_path = os.path.join(root, "data/clinical/test.jsonl")
    write_jsonl([r for s in CLIN for i, r in enumerate(x for x in full_rows if x["source"] == s) if i % 2 == 0],
                clean_path)

    lat = paths["latency_dir"]
    sample_keys = [f"k{i}" for i in range(5)]
    write_jsonl([{"_header": {}}] + [{"row_key": k} for k in sample_keys], os.path.join(lat, "sample_seed42.jsonl"))
    for stem, secs in REQ.items():
        if stem.startswith("judge"):
            continue
        write_jsonl([{"row_key": k, "seconds": s} for k, s in zip(sample_keys, secs)],
                    os.path.join(lat, f"{stem}_requests.jsonl"))
    judge_rows = [{"_header": {"pass": "main"}}]
    judge_rows += [{"row_key": k, "pass": "main", "status": "ok", "client_seconds": s}
                   for k, s in zip(sample_keys, REQ["judge_m2-metal"])]
    judge_rows.append({"row_key": "extra-covidqa", "pass": "main", "status": "ok", "client_seconds": 999.0})
    write_jsonl(judge_rows, os.path.join(os.path.dirname(paths["judge_metrics"]), "predictions_main.jsonl"))
    if bad_median:
        jp = os.path.join(lat, "nli_t4.json")
        with open(jp) as f:
            d = json.load(f)
        d["summary"]["pooled"]["median_s"] = 123.0
        _write(jp, d)
    return {"paired_bootstrap": pb_path, "lengths": len_path, "g_run": g_run, "clean_test": clean_path,
            "full_rows": full_rows}


def _bars(ax):
    """{label: (heights, yerr half-lengths or None)} for every bar series on ax."""
    out = {}
    for c in ax.containers:
        if isinstance(c, BarContainer):
            heights = [p.get_height() for p in c.patches]
            err = None
            if c.errorbar is not None:
                segs = c.errorbar.lines[2][0].get_segments()
                err = [(s[1][1] - s[0][1]) / 2 for s in segs]
            out[c.get_label()] = (heights, err)
    return out


def _points(ax):
    """{label: (x, y, marker, yerr or None)} for every errorbar point on ax."""
    out = {}
    for c in ax.containers:
        if isinstance(c, ErrorbarContainer) and not isinstance(c, BarContainer):
            line = c.lines[0]
            err = None
            if c.has_yerr and c.lines[2]:
                s = c.lines[2][0].get_segments()[0]
                err = (s[1][1] - s[0][1]) / 2
            out[c.get_label()] = (float(line.get_xdata()[0]), float(line.get_ydata()[0]), line.get_marker(), err)
    return out


def _by_gid(ax, gid):
    return [a for a in ax.get_children() if a.get_gid() == gid]


def _seed_dots(ax):
    """{bar centre x (rounded): sorted y of the seed dots drawn on that bar}."""
    out = {}
    for coll in _by_gid(ax, "seeds"):
        for x, y in coll.get_offsets():
            out.setdefault(round(float(x), 6), []).append(float(y))
    return {k: sorted(v) for k, v in out.items()}


def _bar_centres(ax, label):
    c, = [c for c in ax.containers if isinstance(c, BarContainer) and c.get_label() == label]
    return [round(p.get_x() + p.get_width() / 2, 6) for p in c.patches]


ALL_FIGURES = ("rq1_transfer_auroc", "rq2_adaptation", "rq3_frontier", "rq2_pointrange", "paired_forest",
               "input_lengths", "g_score_distributions", "latency_box")


# ---- files --------------------------------------------------------------------------------------------------

def test_main_writes_pdf_png_and_manifest(tmp_path):
    from PIL import Image

    paths = build_tree(str(tmp_path))
    out = str(tmp_path / "figures")
    assert mf.main(_argv(paths, out)) == 0
    for name in ALL_FIGURES:
        for ext in ("pdf", "png"):
            p = os.path.join(out, f"{name}.{ext}")
            assert os.path.getsize(p) > 1000, p
        dpi = Image.open(os.path.join(out, f"{name}.png")).info["dpi"]
        assert dpi == pytest.approx((300, 300), abs=0.5)
        with open(os.path.join(out, f"{name}.pdf"), "rb") as f:
            assert b"CreationDate" not in f.read()  # reruns from the same inputs give the same bytes
    with open(os.path.join(out, "manifest.json")) as f:
        man = json.load(f)
    assert {"git_sha", "git_dirty", "inputs", "figures"} <= set(man)
    assert set(man["figures"]) == set(ALL_FIGURES)
    assert paths["judge_metrics"] in man["inputs"] and len(man["inputs"][paths["judge_metrics"]]) == 40


# ---- RQ1 ----------------------------------------------------------------------------------------------------

def test_rq1_loader_uses_only_g_runs(tmp_path):
    paths = build_tree(str(tmp_path))
    d = mf.load_rq1(paths["runs_root"], paths["rq1_root"])
    assert d["runs"] == sorted(G_RUNS.values())
    assert d["auroc"]["ragtruth"] == [_auroc("G", "ragtruth", s) for s in sorted(G_RUNS)]


def test_rq1_bars_equal_json(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_rq1(mf.load_rq1(paths["runs_root"], paths["rq1_root"]))
    ax = fig.axes[0]
    (heights, err), = _bars(ax).values()
    vals = [[_auroc("G", s, seed) for seed in sorted(G_RUNS)] for s in SOURCES]
    assert heights == pytest.approx([statistics.mean(v) for v in vals])
    assert err == pytest.approx([statistics.stdev(v) for v in vals])
    assert [t.get_text().split("\n")[0] for t in ax.get_xticklabels()] == ["RAGTruth", "PubMedQA", "CovidQA",
                                                                           "MedHallu"]
    assert ax.get_ylabel() == f"AUROC (mean ± SD, {len(G_RUNS)} seeds)"
    assert ax.get_title() == ""
    chance, = _by_gid(ax, "chance")
    assert set(chance.get_ydata()) == {0.5}
    dots = _seed_dots(ax)
    for x, v in zip(_bar_centres(ax, "G"), vals):
        assert dots[x] == pytest.approx(sorted(v))
    assert not fig.texts  # no footnote: the legend explains the marks
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["seed", "chance (AUROC 0.5)"]


def test_rq1_missing_source_for_a_seed_raises(tmp_path):
    paths = build_tree(str(tmp_path), drop_rq1_source="medhallu")
    with pytest.raises(ValueError, match="medhallu"):
        mf.load_rq1(paths["runs_root"], paths["rq1_root"])


# ---- RQ2 ----------------------------------------------------------------------------------------------------

def test_rq2_both_panels_equal_json(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_rq2(mf.load_rq2(paths["rq2_root"]))
    ax_auc, ax_pr = fig.axes[:2]
    assert (ax_auc.get_ylabel(), ax_pr.get_ylabel()) == ("AUROC", "PR-AUC")
    for ax, fn in ((ax_auc, _auroc), (ax_pr, _prauc)):
        bars = _bars(ax)
        assert list(bars) == ["G", "C", "G+C"]
        for exp, seeds in EXP_RUNS.items():
            vals = [[fn(exp, s, seed) for seed in sorted(seeds)] for s in SOURCES]
            heights, err = bars[exp]
            assert heights == pytest.approx([statistics.mean(v) for v in vals]), exp
            assert err == pytest.approx([statistics.stdev(v) for v in vals]), exp
            dots = _seed_dots(ax)
            for x, v in zip(_bar_centres(ax, exp), vals):
                assert dots[x] == pytest.approx(sorted(v)), exp
        ticks = [t.get_text().split("\n") for t in ax.get_xticklabels()]
        assert [tk[0] for tk in ticks] == ["RAGTruth", "PubMedQA", "CovidQA", "MedHallu"]
        assert [tk[1] for tk in ticks] == ["test", "clean test", "clean test", "clean test"]
    assert not fig.texts  # no footnote
    leg, = fig.legends
    assert "chance (AUROC 0.5)" in [t.get_text() for t in leg.get_texts()]


def test_rq2_divider_between_general_and_clinical(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_rq2(mf.load_rq2(paths["rq2_root"]))
    for ax in fig.axes[:2]:
        div, = _by_gid(ax, "divider")
        assert set(div.get_xdata()) == {0.5}  # between RAGTruth (x=0) and the first clinical source (x=1)
        labels = {t.get_text() for t in ax.texts if t.get_gid() == "group_label"}
        assert labels == {"general", "clinical"}


def test_rq2_prevalence_marks_sit_at_json_prevalence(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_rq2(mf.load_rq2(paths["rq2_root"]))
    ax_auc, ax_pr = fig.axes[:2]
    marks, = _by_gid(ax_pr, "prevalence")
    assert isinstance(marks, LineCollection)
    ys = [seg[0][1] for seg in marks.get_segments()]
    assert ys == pytest.approx([PREV[s][0] / PREV[s][1] for s in SOURCES])
    assert not _by_gid(ax_auc, "prevalence")


def test_rq2_prevalence_mismatch_raises(tmp_path):
    paths = build_tree(str(tmp_path), rq2_prev_override=(("C", 43), "ragbench_covidqa"))
    with pytest.raises(ValueError, match="ragbench_covidqa"):
        mf.load_rq2(paths["rq2_root"])


# ---- RQ3 frontier -------------------------------------------------------------------------------------------

EXPECTED_POINTS = [  # (label prefix, latency file, AUROC key, marker, priced)
    ("G (T4 GPU", "g_t4", "g", "o", True),
    ("C (T4 GPU", "g_t4", "c", "o", True),
    ("G+C (T4 GPU", "g_t4", "gc", "o", True),
    ("NLI (T4 GPU", "nli_t4", "nli", "o", True),
    ("G (M2 CPU", "g_m2-cpu", "g", "^", False),
    ("NLI (M2 CPU", "nli_m2-cpu", "nli", "^", False),
    ("Judge (M2 GPU", "judge_m2-metal", "judge", "s", False),
]


def _dodge(prefix, lat):
    """Expected horizontal offset factor: only the G-family points sharing G's T4 latency are dodged."""
    return mf.DODGE[prefix.split(" (")[0]] if lat == "g_t4" else 1.0


def test_frontier_points_equal_json(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_frontier(mf.load_frontier(paths["judge_metrics"], paths["latency_dir"]))
    assert len(fig.axes) == 2
    for ax, src in zip(fig.axes, STRATA):
        assert ax.get_xscale() == "log"
        assert ax.get_ylabel() == "AUROC"
        assert ax.get_ylim()[0] == 0.25
        assert ax.get_legend() is None  # one shared figure legend instead
        pts = _points(ax)
        assert len(pts) == len(EXPECTED_POINTS)
        for prefix, lat, key, marker, priced in EXPECTED_POINTS:
            label, = [lb for lb in pts if lb.startswith(prefix)]
            assert "$" not in label, label
            x, y, mk, err = pts[label]
            assert x == pytest.approx(LAT[lat][src] * _dodge(prefix, lat)), label
            a = FR_AUC[src][key]
            assert y == pytest.approx(a[0] if isinstance(a, tuple) else a), label
            assert mk == marker, label
            if isinstance(a, tuple) and lat == "g_t4":
                assert err == pytest.approx(a[1]), label


def test_frontier_dodge_is_applied_and_true_latency_kept(tmp_path):
    paths = build_tree(str(tmp_path))
    data = mf.load_frontier(paths["judge_metrics"], paths["latency_dir"])
    assert mf.DODGE == {"G": pytest.approx(1 / 1.2), "C": 1.0, "G+C": pytest.approx(1.2)}
    fig = mf.plot_frontier(data)
    pts = _points(fig.axes[0])
    xs = [pts[lb][0] for lb in pts if lb.split(" (")[0] in ("G", "C", "G+C") and "T4" in lb]
    assert len(set(xs)) == 3  # visibly separated
    for src in STRATA:  # the data (and so the manifest) keep the measured latency
        for p in data["strata"][src]["points"]:
            assert p["median_latency_s"] == LAT[p["latency_file"]][src]
            assert p["plot_x"] == pytest.approx(p["median_latency_s"] * p["x_offset_factor"])

    out = str(tmp_path / "figures")
    mf.main(_argv(paths, out))
    with open(os.path.join(out, "manifest.json")) as f:
        man = json.load(f)
    for src in STRATA:
        for p in man["figures"]["rq3_frontier"][src]["points"]:
            assert p["median_latency_s"] == LAT[p["latency_file"]][src]


def test_frontier_cost_annotations(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_frontier(mf.load_frontier(paths["judge_metrics"], paths["latency_dir"]))
    for ax, src in zip(fig.axes, STRATA):
        (g_note,), (nli_note,) = _by_gid(ax, "cost_g"), _by_gid(ax, "cost_nli")
        assert g_note.get_text() == f"G, C, G+C: ${mf.fmt_cost(COST['g_t4'][src])} per 1k"
        assert nli_note.get_text() == f"NLI: ${mf.fmt_cost(COST['nli_t4'][src])} per 1k"
        assert g_note.xy[0] == pytest.approx(LAT["g_t4"][src])      # placed at the G-family cluster
        assert nli_note.xy[0] == pytest.approx(LAT["nli_t4"][src])  # and at the T4 NLI point
        assert len([t for t in ax.texts if "$" in t.get_text()]) == 2  # no cost elsewhere


def test_frontier_shared_legend(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_frontier(mf.load_frontier(paths["judge_metrics"], paths["latency_dir"]))
    leg, = fig.legends
    texts = [t.get_text() for t in leg.get_texts()]
    for name in ("G", "C", "G+C", "NLI", "Judge", "T4 GPU", "M2 CPU", "M2 GPU"):
        assert name in texts
    assert not any("$" in t for t in texts)


def test_frontier_has_no_footnote(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_frontier(mf.load_frontier(paths["judge_metrics"], paths["latency_dir"]))
    assert not fig.texts  # the dissertation caption explains the horizontal offset


def test_frontier_interval_half_widths_in_manifest(tmp_path):
    paths = build_tree(str(tmp_path))
    out = str(tmp_path / "figures")
    mf.main(_argv(paths, out))
    with open(os.path.join(out, "manifest.json")) as f:
        man = json.load(f)
    for src in STRATA:
        ci = man["figures"]["rq3_frontier"][src]["judge_vs_gc_auroc_ci"]
        assert ci["comparison"] == "Judge - G+C"
        assert ci["half_width"] == pytest.approx((JGC_CI[src]["hi"] - JGC_CI[src]["lo"]) / 2)


def test_fmt_cost():  # 2 significant figures, trailing zeros kept
    assert mf.fmt_cost(0.010438674937749656) == "0.010"
    assert mf.fmt_cost(0.16070855248566698) == "0.16"
    assert mf.fmt_cost(0.009244649728332619) == "0.0092"
    assert mf.fmt_cost(12.3) == "12"


def test_frontier_sample_sha_mismatch_raises(tmp_path):
    paths = build_tree(str(tmp_path), latency_sha="deadbeef")
    with pytest.raises(ValueError, match="g_m2-cpu"):
        mf.load_frontier(paths["judge_metrics"], paths["latency_dir"])


# ---- committed results ----------------------------------------------------------------------------------------

REAL = {"runs_root": "runs", "rq1_root": "results/rq1", "rq2_root": "results/rq2",
        "judge_metrics": "results/judge/qwen2.5-14b/metrics.json", "latency_dir": "results/latency"}


def _load(path):
    with open(path) as f:
        return json.load(f)


@pytest.mark.skipif(not all(os.path.exists(p) for p in REAL.values()), reason="committed results not present")
def test_committed_results_plot_their_json_values():
    # RQ1: G runs from config snapshots; RAGTruth from runs/, clinical clean from results/rq1/.
    g_runs = sorted(r for r in os.listdir("runs")
                    if os.path.exists(f"runs/{r}/config_snapshot.json")
                    and _load(f"runs/{r}/config_snapshot.json").get("experiment") == "G")
    assert len(g_runs) >= 3
    vals = [[_load(f"runs/{r}/metrics.json")["per_source"]["ragtruth"]["roc_auc"] for r in g_runs]]
    vals += [[_load(f"results/rq1/{r}.json")["test_clean"][s]["roc_auc"] for r in g_runs] for s in CLIN]
    (heights, err), = _bars(mf.plot_rq1(mf.load_rq1(REAL["runs_root"], REAL["rq1_root"])).axes[0]).values()
    assert heights == pytest.approx([statistics.mean(v) for v in vals])
    assert err == pytest.approx([statistics.stdev(v) for v in vals])

    # RQ2: every results/rq2/*.json, grouped by experiment.
    recs = [_load(os.path.join("results/rq2", f)) for f in sorted(os.listdir("results/rq2")) if f.endswith(".json")]
    fig = mf.plot_rq2(mf.load_rq2(REAL["rq2_root"]))
    for ax, metric in zip(fig.axes[:2], ("roc_auc", "pr_auc")):
        bars = _bars(ax)
        for exp in ("G", "C", "G+C"):
            mine = [r for r in recs if r["experiment"] == exp]
            assert len(mine) >= 3, exp
            cols = [[r["general"]["ragtruth"][metric] for r in mine]]
            cols += [[r["test"][s][metric] for r in mine] for s in CLIN]
            assert bars[exp][0] == pytest.approx([statistics.mean(v) for v in cols]), (exp, metric)
            assert bars[exp][1] == pytest.approx([statistics.stdev(v) for v in cols]), (exp, metric)
    marks, = _by_gid(fig.axes[1], "prevalence")
    prev = [recs[0]["general"]["ragtruth"]["prevalence"]] + [recs[0]["test"][s]["prevalence"] for s in CLIN]
    assert [seg[0][1] for seg in marks.get_segments()] == pytest.approx(prev)

    # RQ3: judge strata for accuracy, latency files for x and cost.
    jm = _load(REAL["judge_metrics"])
    fig = mf.plot_frontier(mf.load_frontier(REAL["judge_metrics"], REAL["latency_dir"]))
    for ax, src in zip(fig.axes[:2], STRATA):
        pts = _points(ax)
        st = jm["strata"][src]
        for prefix, lat, key, marker, priced in EXPECTED_POINTS:
            label, = [lb for lb in pts if lb.startswith(prefix)]
            lj = _load(f"results/latency/{lat}.json")
            y = st[key]["spread"]["roc_auc"]["mean"] if key in ("g", "c", "gc") else st[key]["roc_auc"]
            x = lj["summary"]["per_source"][src]["median_s"] * _dodge(prefix, lat)
            assert pts[label][0] == pytest.approx(x), label
            assert pts[label][1] == pytest.approx(y), label
            assert pts[label][2] == marker, label
            if priced:
                gid = "cost_g" if lat == "g_t4" else "cost_nli"
                note, = _by_gid(ax, gid)
                assert f"${mf.fmt_cost(lj['cost']['per_source_cost_per_1000'][src])}" in note.get_text()
        diff = [c for c in jm["bootstrap"]["sources"][src]["comparisons"]
                if c["name"] == "Judge - G+C"][0]["summary"]["seed_averaged"]["roc_auc"]["diff"]
        hw = mf.load_frontier(REAL["judge_metrics"], REAL["latency_dir"])["strata"][src]["judge_vs_gc_auroc_ci"]
        assert hw["half_width"] == pytest.approx((diff["hi"] - diff["lo"]) / 2)


# ---- rq2_pointrange -------------------------------------------------------------------------------------------

def _ranges(ax):
    """{label: (x list, y list, yerr half-lengths)} for every errorbar series on ax."""
    out = {}
    for c in ax.containers:
        if isinstance(c, ErrorbarContainer):
            line = c.lines[0]
            err = [(s[1][1] - s[0][1]) / 2 for s in c.lines[2][0].get_segments()] if c.lines[2] else None
            out[c.get_label()] = ([float(v) for v in line.get_xdata()], [float(v) for v in line.get_ydata()], err)
    return out


def test_pointrange_equals_json(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_rq2_pointrange(mf.load_rq2(paths["rq2_root"]))
    ax_auc, ax_pr = fig.axes[:2]
    assert ax_auc.get_shared_x_axes().joined(ax_auc, ax_pr)
    assert ax_auc.get_ylim()[0] == 0.4
    assert ax_auc.get_ylabel().startswith("AUROC") and ax_pr.get_ylabel().startswith("PR-AUC")
    for ax, fn in ((ax_auc, _auroc), (ax_pr, _prauc)):
        rng = _ranges(ax)
        assert list(rng) == ["G", "C", "G+C"]
        dots = _seed_dots(ax)
        for exp, seeds in EXP_RUNS.items():
            vals = [[fn(exp, s, seed) for seed in sorted(seeds)] for s in SOURCES]
            xs, ys, err = rng[exp]
            assert ys == pytest.approx([statistics.mean(v) for v in vals]), exp
            assert err == pytest.approx([statistics.stdev(v) for v in vals]), exp
            for x, v in zip(xs, vals):
                assert dots[round(x, 6)] == pytest.approx(sorted(v)), exp
        div, = _by_gid(ax, "divider")
        assert set(div.get_xdata()) == {0.5}
        assert {t.get_text() for t in ax.texts if t.get_gid() == "group_label"} == {"general", "clinical"}
    chance, = _by_gid(ax_auc, "chance")
    assert set(chance.get_ydata()) == {0.5}
    marks, = _by_gid(ax_pr, "prevalence")
    assert [seg[0][1] for seg in marks.get_segments()] == pytest.approx([PREV[s][0] / PREV[s][1] for s in SOURCES])
    assert not fig.texts
    leg, = fig.legends
    assert {"G", "C", "G+C", "seed", "chance (AUROC 0.5)", "prevalence"} <= {t.get_text() for t in leg.get_texts()}


def test_pointrange_below_axis_raises(tmp_path):
    paths = build_tree(str(tmp_path))
    d = mf.load_rq2(paths["rq2_root"])
    d["roc_auc"]["C"]["ragtruth"] = [0.30, 0.31]
    with pytest.raises(ValueError, match="0.4"):
        mf.plot_rq2_pointrange(d)


# ---- paired_forest --------------------------------------------------------------------------------------------

def test_forest_equals_json(tmp_path):
    paths = build_tree(str(tmp_path))
    fig = mf.plot_forest(mf.load_forest(paths["paired_bootstrap"], paths["judge_metrics"]))
    ax, = fig.axes
    rows = {}
    for c in ax.containers:
        if isinstance(c, ErrorbarContainer):
            segs = c.lines[2][0].get_segments()
            for x, y, s in zip(c.lines[0].get_xdata(), c.lines[0].get_ydata(), segs):
                rows[float(y)] = (c.get_label(), float(x), float(s[0][0]), float(s[1][0]))
    ticks = {float(t): lab.get_text() for t, lab in zip(ax.get_yticks(), ax.get_yticklabels())}
    expected = [(mf.PRIMARY_BLOCK, c, s, v, PB_N[s]) for (c, s), v in PB.items()]
    expected += [("secondary (405 rows)", "Judge - G+C", s, (JGC_CI[s]["point"], JGC_CI[s]["lo"], JGC_CI[s]["hi"]),
                  JUDGE_N[s]) for s in mf.FOREST_SOURCES]
    assert len(rows) == len(expected) == 8
    got = sorted(rows.items(), reverse=True)  # top to bottom
    for (y, (block, pt, lo, hi)), (eb, comp, src, (ept, elo, ehi), n) in zip(got, expected):
        assert block == eb
        assert (pt, lo, hi) == pytest.approx((ept, elo, ehi)), (comp, src)
        assert comp in ticks[y] and mf.DISPLAY[src] in ticks[y] and f"n={n}" in ticks[y]
    assert not any(lab.startswith("C - G ") for lab in ticks.values())  # the non-primary cell is not drawn
    zero, = _by_gid(ax, "zero")
    assert set(zero.get_xdata()) == {0}
    assert {t.get_text() for t in ax.texts if t.get_gid() == "block_label"} == {"primary (pre-specified)",
                                                                                "secondary (405 rows)"}
    assert ax.get_xlabel() == ("AUROC difference (first minus second method in each label)\n"
                               "point and 95% paired cluster-bootstrap CI")
    assert not fig.texts


# ---- input_lengths --------------------------------------------------------------------------------------------

def test_input_lengths_histograms_and_lines(tmp_path):
    import numpy as np
    paths = build_tree(str(tmp_path))
    fig = mf.plot_input_lengths(mf.load_lengths(paths["lengths"]))
    assert len(fig.axes) == 2
    for ax, ds in zip(fig.axes, ("general", "clinical")):
        L = np.array(LEN_TRAIN[ds], dtype=float)
        if ds == "general":  # one step line per source; their sum is the whole panel
            parts = {s: _by_gid(ax, f"hist {s}")[0] for s in mf.LENGTH_SPLIT_BY_SOURCE["general"]}
            for s, step in parts.items():
                sub = [t for i, t in enumerate(LEN_TRAIN[ds]) if _len_source(ds, i) == s]
                values, edges, _ = step.get_data()
                assert list(values) == list(np.histogram(sub, bins=edges)[0]), s
            values = sum(step.get_data()[0] for step in parts.values())
        else:
            step, = _by_gid(ax, "hist")
            values, edges, _ = step.get_data()
        assert list(values) == list(np.histogram(L, bins=edges)[0])
        assert edges[0] == 0 and (np.diff(edges) == mf.LENGTH_BIN).all() and edges[-1] >= L.max()
        (w,), (m2,), (p95,) = _by_gid(ax, "window"), _by_gid(ax, "mean2sd"), _by_gid(ax, "p95")
        assert set(w.get_xdata()) == {1024}
        assert m2.get_xdata()[0] == pytest.approx(L.mean() + 2 * L.std(ddof=1))
        assert p95.get_xdata()[0] == pytest.approx(np.percentile(L, 95))
        assert ax.get_yscale() == "log"
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any("1,024" in t for t in texts) and any("mean + 2 SD" in t for t in texts) and any("p95" in t for t in texts)
        assert "train" in ax.get_title()
    assert not fig.texts


# ---- g_score_distributions --------------------------------------------------------------------------------------

def test_g_scores_histograms_and_thresholds(tmp_path):
    import numpy as np
    paths = build_tree(str(tmp_path))
    fig = mf.plot_g_scores(mf.load_g_scores(paths["runs_root"], paths["rq1_root"], paths["g_run"], paths["clean_test"]))
    assert len(fig.axes) == 4
    for ax, src in zip(fig.axes, SOURCES):
        rows = _probs(src)
        if src != "ragtruth":
            rows = rows[::2]  # the clean rows
        for label, gid in ((0, "faithful"), (1, "hallucinated")):
            step, = _by_gid(ax, gid)
            values, edges, _ = step.get_data()
            assert edges == pytest.approx(np.arange(0, 1.0001, 0.05))
            probs = [p for y, p in rows if y == label]
            assert list(values) == pytest.approx(list(np.histogram(probs, bins=edges, density=True)[0])), (src, gid)
        rt, = _by_gid(ax, "thr_ragtruth_val")
        assert set(rt.get_xdata()) == {THR["ragtruth_val"]}
        clin = _by_gid(ax, "thr_clinical_val")
        if src == "ragtruth":
            assert not clin
        else:
            assert set(clin[0].get_xdata()) == {THR["clinical_val"][src]["threshold"]}
        assert mf.DISPLAY[src] in ax.get_title()
    assert not fig.texts


# ---- latency_box ----------------------------------------------------------------------------------------------

def test_latency_box_medians_equal_json(tmp_path):
    import numpy as np
    paths = build_tree(str(tmp_path))
    fig = mf.plot_latency_box(mf.load_latency_requests(paths["latency_dir"], paths["judge_metrics"]))
    ax, = fig.axes
    assert ax.get_yscale() == "log"
    assert "1.5" in ax.get_ylabel() and "IQR" in ax.get_ylabel()
    for method, stem in mf.BOX_ITEMS:
        med, = _by_gid(ax, f"median {stem}")
        assert list(med.get_ydata()) == pytest.approx([POOLED[stem]] * 2)
        assert med.get_ydata()[0] == pytest.approx(np.median(REQ[stem]))  # the extra judge row (999 s) is excluded
    assert len([t for t in ax.get_xticklabels() if t.get_text()]) == len(mf.BOX_ITEMS)


def test_latency_box_median_mismatch_raises(tmp_path):
    paths = build_tree(str(tmp_path), bad_median=True)
    with pytest.raises(ValueError, match="nli_t4"):
        mf.load_latency_requests(paths["latency_dir"], paths["judge_metrics"])


# ---- committed results, second set ------------------------------------------------------------------------------

@pytest.mark.skipif(not all(os.path.exists(p) for p in list(REAL.values()) + [
    "results/paired_bootstrap.json", "results/analysis_2026-12-02/input_lengths.jsonl.gz", "data/clinical/test.jsonl"]),
    reason="committed results not present")
def test_committed_results_second_set():
    import numpy as np
    from utils.io import read_jsonl
    # forest: the primary cells of results/paired_bootstrap.json
    pb = _load("results/paired_bootstrap.json")
    d = mf.load_forest("results/paired_bootstrap.json", REAL["judge_metrics"])
    prim = [r for r in d["rows"] if r["block"] == mf.PRIMARY_BLOCK]
    assert [(r["comparison"], r["source"]) for r in prim] == [(c, s) for c, s, _ in pb["primary"]]
    for r in prim:
        cell, = [c for c in pb["sources"][r["source"]]["comparisons"] if c["name"] == r["comparison"]]
        diff = cell["summary"]["seed_averaged"]["roc_auc"]["diff"]
        assert (r["point"], r["lo"], r["hi"]) == (diff["point"], diff["lo"], diff["hi"])
    # lengths: train totals from the committed per-row file
    recs = read_jsonl("results/analysis_2026-12-02/input_lengths.jsonl.gz")
    fig = mf.plot_input_lengths(mf.load_lengths("results/analysis_2026-12-02/input_lengths.jsonl.gz"))
    for ax, ds in zip(fig.axes, ("general", "clinical")):
        L = np.array([r["total"] for r in recs if r["dataset"] == ds and r["split"] == "train"], dtype=float)
        hists = [a for a in ax.get_children() if str(a.get_gid()).startswith("hist")]
        assert sum(h.get_data()[0].sum() for h in hists) == len(L)
        assert _by_gid(ax, "p95")[0].get_xdata()[0] == pytest.approx(np.percentile(L, 95))
    # latency: box medians equal the JSON medians
    fig = mf.plot_latency_box(mf.load_latency_requests(REAL["latency_dir"], REAL["judge_metrics"]))
    for method, stem in mf.BOX_ITEMS:
        med = _by_gid(fig.axes[0], f"median {stem}")[0].get_ydata()[0]
        assert med == pytest.approx(_load(f"results/latency/{stem}.json")["summary"]["pooled"]["median_s"])
    # G seed 43 thresholds from results/rq1
    g = mf.load_g_scores(REAL["runs_root"], REAL["rq1_root"], mf.G_SCORE_RUN, "data/clinical/test.jsonl")
    m = _load(f"results/rq1/{mf.G_SCORE_RUN}/metrics.json")
    assert g["thr_ragtruth_val"] == m["thresholds"]["ragtruth_val"]
    for s in CLIN:
        assert g["panels"][s]["thr_clinical_val"] == m["thresholds"]["clinical_val"][s]["threshold"]
        assert len(g["panels"][s]["probs"]) == m["test_clean"][s]["n"]
