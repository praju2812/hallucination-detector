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
JGC_CI = {"ragbench_pubmedqa": {"lo": -0.11, "hi": 0.13}, "ragtruth": {"lo": -0.20, "hi": 0.12}}  # half-widths .12, .16
HW = {"t4": {"device": "cuda", "gpu": "Tesla T4", "cpu_model": "Intel(R) Xeon(R) CPU @ 2.00GHz"},
      "m2-cpu": {"device": "cpu", "gpu": None, "cpu_model": "Apple M2"},
      "m2-metal": {"device": "ollama-metal", "gpu": None, "cpu_model": "Apple M2"}}


def build_tree(root, *, rq2_prev_override=None, latency_sha=None, drop_rq1_source=None):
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
    boot = {"sources": {src: {"comparisons": [
        {"name": "Judge - G", "summary": {"seed_averaged": {"roc_auc": {"diff": {"point": 0, "lo": -0.5, "hi": 0.5}}}}},
        {"name": "Judge - G+C", "summary": {"seed_averaged": {"roc_auc": {"diff": {"point": 0, **JGC_CI[src]}}}}},
    ]} for src in STRATA}}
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
                "summary": {"pooled": {"median_s": 99.0},
                            "per_source": {s: {"n": 100, "median_s": v} for s, v in per.items()}},
                "cost": cost})
    return {"runs_root": runs, "rq1_root": rq1, "rq2_root": rq2, "judge_metrics": judge, "latency_dir": lat_dir}


def _argv(paths, out):
    return ["--runs-root", paths["runs_root"], "--rq1-root", paths["rq1_root"], "--rq2-root", paths["rq2_root"],
            "--judge-metrics", paths["judge_metrics"], "--latency-dir", paths["latency_dir"], "--out", out]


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


# ---- files --------------------------------------------------------------------------------------------------

def test_main_writes_pdf_png_and_manifest(tmp_path):
    from PIL import Image

    paths = build_tree(str(tmp_path))
    out = str(tmp_path / "figures")
    assert mf.main(_argv(paths, out)) == 0
    for name in ("rq1_transfer_auroc", "rq2_adaptation", "rq3_frontier"):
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
    assert set(man["figures"]) == {"rq1_transfer_auroc", "rq2_adaptation", "rq3_frontier"}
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
