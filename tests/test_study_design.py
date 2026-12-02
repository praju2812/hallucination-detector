"""Study design diagram (scripts/make_study_design.py): files are written reproducibly, and every count written in
the boxes equals the committed files.

Run: python -m pytest tests/test_study_design.py
"""

import json
import os

import pytest

pytest.importorskip("matplotlib")  # figures-only dependency (requirements-figures.txt)

from scripts import make_study_design as sd  # noqa: E402
from utils.io import read_jsonl  # noqa: E402


def test_main_writes_png_and_pdf_reproducibly(tmp_path):
    from PIL import Image

    a, b = tmp_path / "a", tmp_path / "b"
    assert sd.main(["--out", str(a)]) == 0 and sd.main(["--out", str(b)]) == 0
    for ext in ("png", "pdf"):
        pa, pb = a / f"study_design.{ext}", b / f"study_design.{ext}"
        assert pa.stat().st_size > 1000
        assert pa.read_bytes() == pb.read_bytes(), ext  # same script, same bytes
    assert Image.open(a / "study_design.png").info["dpi"] == pytest.approx((300, 300), abs=0.5)
    assert b"CreationDate" not in (a / "study_design.pdf").read_bytes()


def test_box_text_uses_the_counts():
    fig = sd.build_figure()
    text = " | ".join(t.get_text() for t in fig.axes[0].texts)
    for n in sd.N_TRAIN.values():
        assert f"{n:,} rows" in text
    assert f"({sd.N_JUDGE_ROWS} rows)" in text
    assert f"{sd.N_LATENCY_REQUESTS} requests" in text
    assert f"{sd.N_PRIMARY} pre-specified primary" in text


FILES = ["data/unified_v2/train.jsonl", "data/clinical/train.jsonl.gz", "results/judge/qwen2.5-14b/metrics.json",
         "results/latency/sample_seed42.jsonl", "results/paired_bootstrap.json"]


@pytest.mark.skipif(not all(os.path.exists(p) for p in FILES), reason="committed data/results not present")
def test_counts_equal_committed_files():
    g, c = len(read_jsonl(FILES[0])), len(read_jsonl(FILES[1]))
    assert sd.N_TRAIN == {"G": g, "C": c, "G+C": g + c}
    with open(FILES[2]) as f:
        assert json.load(f)["n_rows"] == sd.N_JUDGE_ROWS
    assert sum("row_key" in r for r in read_jsonl(FILES[3])) == sd.N_LATENCY_REQUESTS
    with open(FILES[4]) as f:
        assert len(json.load(f)["primary"]) == sd.N_PRIMARY
