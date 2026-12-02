"""Study design diagram: data -> preparation -> detectors -> evaluation (a schematic; no results are plotted).

The row counts and sizes in the boxes are written as text; tests/test_study_design.py checks each one against the
committed files (training rows, judge rows, latency requests, primary comparisons).

Run from the repo root (needs requirements-figures.txt):
    python -m scripts.make_study_design
Writes results/figures/study_design.png (300 dpi) and study_design.pdf (no creation date, so reruns give the same file).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

G, C, GC, NLI, JUDGE = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"
GREY, LIGHT = "#555555", "#F3F3F3"
LINE = 0.031  # line height in axes units

# counts written in the boxes (checked against the committed files by tests/test_study_design.py)
N_TRAIN = {"G": 25008, "C": 37114, "G+C": 62122}
N_JUDGE_ROWS = 400 + 5
N_LATENCY_REQUESTS = 400
N_PRIMARY = 4
ax = None
# (text artist, container rect (x, y, w, h)) for every text drawn inside a box or group; build_figure resets it.
# tests/test_study_design.py checks each text's rendered extent lies inside its container.
CONTAINED = []


def box(x, y, w, h, lines, edge=GREY, face=LIGHT, lw=1.0, bold_first=True, size=7.5):
    """Rounded box (x, y = lower left) with centred lines; the first line bold."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                linewidth=lw, edgecolor=edge, facecolor=face))
    top = y + h / 2 + (len(lines) - 1) * LINE / 2
    for i, text in enumerate(lines):
        t = ax.text(x + w / 2, top - i * LINE, text, ha="center", va="center", size=size,
                    weight="bold" if (i == 0 and bold_first) else "normal")
        CONTAINED.append((t, (x, y, w, h)))
    return (x, y, w, h)


def group(x, y, w, h, title_lines, edge=GREY):
    """Dashed group outline with a title at its top."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.014",
                                linewidth=0.9, edgecolor=edge, facecolor="none", linestyle=(0, (4, 2))))
    for i, text in enumerate(title_lines):
        t = ax.text(x + w / 2, y + h - 0.025 - i * LINE, text, ha="center", va="center", size=7.5 if i == 0 else 6.9,
                    weight="bold" if i == 0 else "normal")
        CONTAINED.append((t, (x, y, w, h)))


def arrow(src, dst, src_side="right", dst_side="left", dy_src=0.0, dy_dst=0.0):
    sx = src[0] + src[2] if src_side == "right" else src[0]
    dx = dst[0] if dst_side == "left" else dst[0] + dst[2]
    sy = src[1] + src[3] / 2 + dy_src
    ty = dst[1] + dst[3] / 2 + dy_dst
    ax.annotate("", xy=(dx - 0.004, ty), xytext=(sx + 0.004, sy),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9, shrinkA=0, shrinkB=0,
                                mutation_scale=8))


def build_figure():
    global ax
    CONTAINED.clear()
    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _draw()
    return fig


def _draw():
    # column headers
    cols = {"Data": 0.115, "Preparation": 0.365, "Detectors": 0.615, "Evaluation": 0.875}
    for i, (name, xc) in enumerate(cols.items(), start=1):
        ax.text(xc, 0.965, f"{i}  {name}", ha="center", va="center", size=8.5, weight="bold")

    W = 0.21
    # 1 Data
    gen = box(0.01, 0.62, W, 0.22, ["General data", "RAGTruth: QA, Summary", "(human labels)",
                                     "HaluEval QA (synthetic)"])
    cli = box(0.01, 0.20, W, 0.24, ["Clinical data", "RAGBench PubMedQA,", "CovidQA (LLM labels)",
                                     "MedHallu (synthetic)"])

    # 2 Preparation
    uni = box(0.26, 0.62, W, 0.22, ["Unified schema", "question, context,", "response, label",
                                     "group-based splits"])
    ovl = box(0.26, 0.14, W, 0.34, ["Clinical overlap rule", "drop test/val rows sharing", "a question or an 8+ word",
                                     "passage with train", "→ clean test", "(full test kept as contrast)"])

    # 3 Detectors
    group(0.505, 0.39, 0.22, 0.53, ["Trained detectors", "ModernBERT-base, 3 seeds"])
    g_box = box(0.515, 0.725, 0.20, 0.105, ["G: general train", f"{N_TRAIN['G']:,} rows; selected on", "RAGTruth val"],
                edge=G, lw=1.4)
    c_box = box(0.515, 0.595, 0.20, 0.105, ["C: clinical train", f"{N_TRAIN['C']:,} rows; selected", "on clinical val*"],
                edge=C, lw=1.4)
    gc_box = box(0.515, 0.465, 0.20, 0.105, ["G+C: both", f"{N_TRAIN['G+C']:,} rows; selected", "on clinical val*"],
                 edge=GC, lw=1.4)
    for y_note, text in ((0.441, "*pooled PubMedQA + CovidQA"), (0.414, "clean validation")):
        note = ax.text(0.615, y_note, text, ha="center", va="center", size=6.2, style="italic")
        CONTAINED.append((note, (0.505, 0.39, 0.22, 0.53)))  # inside the trained-detectors group
    group(0.505, 0.03, 0.22, 0.32, ["Zero-shot (no training)"])
    nli = box(0.515, 0.17, 0.20, 0.12, ["NLI baseline", "DeBERTa-v3-large,", "scored per sentence"],
              edge=NLI, lw=1.4)
    jud = box(0.515, 0.045, 0.20, 0.105, ["LLM judge", "Qwen2.5-14B, local"], edge=JUDGE, lw=1.4)

    # 4 Evaluation
    rq1 = box(0.77, 0.73, W, 0.13, ["RQ1  Transfer", "G on the clean", "clinical tests"])
    rq2 = box(0.77, 0.53, W, 0.16, ["RQ2  Adaptation", "C and G+C against G", "on clinical tests", "and RAGTruth"])
    rq3 = box(0.77, 0.21, W, 0.28, ["RQ3  Deployment", "against NLI (all test rows)", f"and the judge ({N_JUDGE_ROWS} rows);",
                                     "latency and cost on", f"{N_LATENCY_REQUESTS} requests (T4, M2)"])
    stats = box(0.77, 0.03, W, 0.14, ["Paired cluster bootstrap", f"{N_PRIMARY} pre-specified primary", "comparisons"],
                face="white")

    # arrows: data -> preparation
    arrow(gen, uni)
    arrow(cli, uni, dy_src=0.05, dy_dst=-0.06)
    arrow(cli, ovl, dy_src=-0.03, dy_dst=0.02)
    # preparation -> detectors
    trained = (0.505, 0.39, 0.22, 0.53)
    zeroshot = (0.505, 0.03, 0.22, 0.32)
    arrow(uni, trained, dy_dst=0.07)
    arrow(ovl, trained, dy_src=0.08, dy_dst=-0.17)
    arrow(ovl, zeroshot, dy_src=-0.08, dy_dst=0.0)
    # detectors -> evaluation
    arrow(g_box, rq1)
    arrow(c_box, rq2, dy_dst=0.0)
    arrow(gc_box, rq2, dy_dst=-0.03)
    arrow(gc_box, rq3, dy_dst=0.08)
    arrow(zeroshot, rq3, dy_src=0.0, dy_dst=-0.05)

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    fig = build_figure()
    written = []
    for ext in ("png", "pdf"):
        path = os.path.join(args.out, f"study_design.{ext}")
        fig.savefig(path, dpi=300, metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None)
        written.append(path)
    plt.close(fig)
    print("wrote " + ", ".join(written), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
