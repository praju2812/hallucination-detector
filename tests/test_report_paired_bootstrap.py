"""Plumbing tests for scripts/report_paired_bootstrap.py. The bootstrap itself is stubbed here
(its spec is tests/test_paired_bootstrap.py), so these pass before the template is written."""

import json

import numpy as np
import pytest

from scripts.report_paired_bootstrap import (
    COMPARISONS,
    METRICS,
    PRIMARY,
    SEEDS,
    check_points,
    compute_source,
    format_report,
    is_primary,
    pair_by_seed,
    seed_summary,
)


def entry(exp, seed, run=None):
    return {"experiment": exp, "seed": seed, "run": run or f"{exp}_{seed}"}


# ---- pair_by_seed ---------------------------------------------------------------------------

def test_pair_by_seed_indexes_experiment_and_seed():
    entries = [entry(e, s) for e in ("G", "C", "G+C") for s in SEEDS]
    out = pair_by_seed(entries)
    assert sorted(out) == ["C", "G", "G+C"]
    assert out["C"][43]["run"] == "C_43"


@pytest.mark.parametrize("bad", ["missing_seed", "duplicate_seed", "extra_seed", "missing_experiment"])
def test_pair_by_seed_raises(bad):
    entries = [entry(e, s) for e in ("G", "C", "G+C") for s in SEEDS]
    if bad == "missing_seed":
        entries = [x for x in entries if not (x["experiment"] == "C" and x["seed"] == 44)]
    elif bad == "duplicate_seed":
        entries.append(entry("G", 42, "G_42_again"))
    elif bad == "extra_seed":
        entries.append(entry("G+C", 45))
    else:
        entries = [x for x in entries if x["experiment"] != "G+C"]
    with pytest.raises(ValueError):
        pair_by_seed(entries)


# ---- primary cells (fixed before the run, 30 Nov) ----------------------------------------------

def test_primary_cells_are_exactly_the_four_pre_specified():
    assert PRIMARY == {
        ("G+C - G", "ragbench_pubmedqa", "roc_auc"),
        ("G+C - G", "ragtruth", "roc_auc"),
        ("NLI - G", "ragbench_pubmedqa", "roc_auc"),
        ("NLI - G", "ragtruth", "roc_auc"),
    }
    assert is_primary("NLI - G", "ragtruth", "roc_auc")
    assert not is_primary("NLI - G", "ragtruth", "pr_auc")
    assert not is_primary("C - G", "ragbench_pubmedqa", "roc_auc")


def test_comparisons_and_interval_count():
    assert [c["name"] for c in COMPARISONS] == ["NLI - G", "NLI - G+C", "C - G", "G+C - G"]
    assert {c["name"]: (c["ref"], c["other"]) for c in COMPARISONS} == {
        "NLI - G": ("G", "NLI"), "NLI - G+C": ("G+C", "NLI"), "C - G": ("G", "C"), "G+C - G": ("G", "G+C")}
    assert len(COMPARISONS) * 4 * len(METRICS) == 32


# ---- seed_summary -----------------------------------------------------------------------------

def cell(point, lo, hi):
    return {"point": point, "lo": lo, "hi": hi}


def boot_result(diff_point, lo, hi):
    return {m: {"ref": cell(0.5, 0.4, 0.6), "other": cell(0.5 + diff_point, 0.4, 0.7),
                "diff": cell(diff_point, lo, hi), "n_valid": 10} for m in METRICS}


def test_seed_summary_spread_and_count_excluding_zero():
    per_seed = [boot_result(0.10, 0.02, 0.18), boot_result(0.05, -0.01, 0.11), boot_result(-0.03, -0.09, -0.01)]
    out = seed_summary(per_seed)
    assert out["roc_auc"]["mean"] == pytest.approx(0.04)
    assert out["roc_auc"]["std"] == pytest.approx(np.std([0.10, 0.05, -0.03], ddof=1))
    assert out["roc_auc"]["n_ci_excluding_zero"] == 2
    assert out["roc_auc"]["n_seeds"] == 3


def test_seed_summary_none_interval_is_not_counted():
    out = seed_summary([boot_result(0.1, None, None), boot_result(0.1, 0.05, 0.2)])
    assert out["pr_auc"]["n_ci_excluding_zero"] == 1


# ---- compute_source (stubbed bootstrap) -----------------------------------------------------------

def preds(n, seed, offset):
    rng = np.random.default_rng(seed)
    return [{"row_key": f"k{i}", "label": i % 2, "group_id": f"g{i // 2}",
             "prob": float(np.clip(0.3 * (i % 2) + rng.uniform(0, 0.7) + offset, 0, 1))} for i in range(n)]


def methods():
    out = {e: {s: preds(20, s, k * 0.01) for s in SEEDS} for k, e in enumerate(("G", "C", "G+C"))}
    out["NLI"] = {None: preds(20, 0, 0.0)}
    return out


class StubBoot:
    def __init__(self):
        self.calls = []

    def __call__(self, labels, groups, probs_ref, probs_other, metric_fns, n_boot, seed, alpha):
        self.calls.append({"n_ref": len(probs_ref), "n_other": len(probs_other),
                           "ref0": probs_ref[0].copy(), "other0": probs_other[0].copy(), "seed": seed, "n_boot": n_boot})
        return boot_result(0.01, -0.02, 0.04)


def test_compute_source_calls_per_seed_then_summary_with_matched_seeds():
    m = methods()
    stub = StubBoot()
    out = compute_source("ragtruth", m, stub, n_boot=7, boot_seed=3)
    # 4 comparisons x (3 per-seed + 1 summary)
    assert len(stub.calls) == 16
    assert all(c["seed"] == 3 and c["n_boot"] == 7 for c in stub.calls)
    names = [c["name"] for c in out["comparisons"]]
    assert names == ["NLI - G", "NLI - G+C", "C - G", "G+C - G"]
    # C - G, seed 43: ref is G seed 43 and other is C seed 43
    c_g = 8 + 1
    assert stub.calls[c_g]["ref0"].tolist() == [p["prob"] for p in m["G"][43]]
    assert stub.calls[c_g]["other0"].tolist() == [p["prob"] for p in m["C"][43]]
    # summaries: 3 refs; NLI side has one list, trained side three
    assert (stub.calls[3]["n_ref"], stub.calls[3]["n_other"]) == (3, 1)
    assert (stub.calls[15]["n_ref"], stub.calls[15]["n_other"]) == (3, 3)
    assert out["n"] == 20 and out["n_pos"] == 10 and out["n_groups"] == 10
    assert out["prevalence"] == pytest.approx(0.5)


def test_compute_source_marks_primary_cells():
    out = compute_source("ragtruth", methods(), StubBoot(), n_boot=1, boot_seed=0)
    flags = {(c["name"], mm): c["summary"]["primary"][mm] for c in out["comparisons"] for mm in METRICS}
    assert flags[("NLI - G", "roc_auc")] and flags[("G+C - G", "roc_auc")]
    assert not flags[("NLI - G", "pr_auc")] and not flags[("C - G", "roc_auc")]


def test_compute_source_raises_when_rows_differ():
    m = methods()
    m["C"][44] = m["C"][44][:-1]
    with pytest.raises(ValueError):
        compute_source("ragtruth", m, StubBoot(), n_boot=1, boot_seed=0)


def test_format_report_mentions_pre_specification():
    out = {"n_boot": 2000, "boot_seed": 0, "sources": {"ragtruth": compute_source("ragtruth", methods(), StubBoot(), 1, 0)},
           "inputs": {}, "report_git_sha": "abc", "report_git_dirty": False}
    text = format_report(out)
    assert "32 intervals" in text
    assert "no multiplicity correction" in text
    assert "labelling convention" in text
    assert "**primary**" in text
    assert "—" not in text          # no em dashes in reports
    json.dumps(out)


# ---- check_points ------------------------------------------------------------------------------

def test_check_points_accepts_matching_and_rejects_mismatch():
    ps = preds(20, 1, 0.0)
    y = np.array([p["label"] for p in ps]); pr = np.array([p["prob"] for p in ps])
    from sklearn.metrics import average_precision_score, roc_auc_score
    rec = {"pr_auc": float(average_precision_score(y, pr)), "roc_auc": float(roc_auc_score(y, pr))}
    check_points(ps, rec, "x")
    with pytest.raises(ValueError):
        check_points(ps, {**rec, "roc_auc": rec["roc_auc"] + 1e-6}, "x")
