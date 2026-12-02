"""Spec for src/paired_bootstrap.py.

paired_cluster_bootstrap is a TEMPLATE (Prajakta writes the body): its tests fail with NotImplementedError until then.
align_predictions is plumbing and is tested as written.
"""

import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.paired_bootstrap import align_predictions, paired_cluster_bootstrap
from src.rq1 import cluster_bootstrap_ci

FNS = {
    "pr_auc": lambda y, p: float(average_precision_score(y, p)),
    "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
}


def toy(n_groups=40, rows_per_group=3, seed=1):
    """Labels, groups and two noisy score vectors; every group has its own rows, both classes overall."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], rows_per_group)
    labels = rng.integers(0, 2, size=len(groups))
    labels[0], labels[1] = 0, 1
    p_a = np.clip(0.3 * labels + rng.normal(0.4, 0.2, size=len(groups)), 0.001, 0.999)
    p_b = np.clip(0.5 * labels + rng.normal(0.3, 0.2, size=len(groups)), 0.001, 0.999)
    return labels, groups, p_a, p_b


# ---- paired_cluster_bootstrap (template) ----------------------------------------------------

def test_identical_methods_give_zero_difference():
    y, g, a, _ = toy()
    out = paired_cluster_bootstrap(y, g, [a], [a.copy()], FNS, n_boot=200, seed=0)
    for m in FNS:
        assert out[m]["diff"]["point"] == pytest.approx(0.0, abs=1e-12)
        assert out[m]["diff"]["lo"] == pytest.approx(0.0, abs=1e-12)
        assert out[m]["diff"]["hi"] == pytest.approx(0.0, abs=1e-12)


def test_single_method_cis_match_cluster_bootstrap_ci():
    """Same seed, same draw convention: each side on its own reproduces src.rq1.cluster_bootstrap_ci exactly."""
    y, g, a, b = toy()
    out = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=300, seed=7)
    ref = cluster_bootstrap_ci(y, a, g, FNS, n_boot=300, seed=7)
    other = cluster_bootstrap_ci(y, b, g, FNS, n_boot=300, seed=7)
    for m in FNS:
        for side, oracle in (("ref", ref), ("other", other)):
            assert out[m][side]["point"] == pytest.approx(oracle[m]["point"], abs=1e-12)
            assert out[m][side]["lo"] == pytest.approx(oracle[m]["lo"], abs=1e-12)
            assert out[m][side]["hi"] == pytest.approx(oracle[m]["hi"], abs=1e-12)
        assert out[m]["n_valid"] == ref[m]["n_valid"]


def test_pairing_same_rows_for_both_methods():
    """other = a strictly increasing transform of ref: same ranking on ANY row set, so the AUROC and PR-AUC difference
    is 0 in every resample. Resampling the two methods independently would give a CI wider than [0, 0]."""
    y, g, a, _ = toy()
    out = paired_cluster_bootstrap(y, g, [a], [a ** 2], FNS, n_boot=300, seed=3)
    for m in FNS:
        assert out[m]["diff"]["lo"] == pytest.approx(0.0, abs=1e-12)
        assert out[m]["diff"]["hi"] == pytest.approx(0.0, abs=1e-12)


def test_diff_point_is_other_minus_ref():
    y, g, a, b = toy()
    out = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=50, seed=0)
    for m, fn in FNS.items():
        assert out[m]["ref"]["point"] == pytest.approx(fn(y, a))
        assert out[m]["other"]["point"] == pytest.approx(fn(y, b))
        assert out[m]["diff"]["point"] == pytest.approx(fn(y, b) - fn(y, a))


def test_seed_averaged_point_is_mean_of_per_seed_differences():
    y, g, a1, b1 = toy(seed=1)
    _, _, a2, b2 = toy(seed=2)
    _, _, a3, b3 = toy(seed=3)
    out = paired_cluster_bootstrap(y, g, [a1, a2, a3], [b1, b2, b3], FNS, n_boot=50, seed=0)
    for m, fn in FNS.items():
        per_seed = [fn(y, b) - fn(y, a) for a, b in ((a1, b1), (a2, b2), (a3, b3))]
        assert out[m]["diff"]["point"] == pytest.approx(np.mean(per_seed))
        assert out[m]["ref"]["point"] == pytest.approx(np.mean([fn(y, a) for a in (a1, a2, a3)]))


def test_one_other_against_three_refs():
    """The NLI case: one deterministic method against three seeds."""
    y, g, a1, b = toy(seed=1)
    _, _, a2, _ = toy(seed=2)
    _, _, a3, _ = toy(seed=3)
    out = paired_cluster_bootstrap(y, g, [a1, a2, a3], [b], FNS, n_boot=50, seed=0)
    for m, fn in FNS.items():
        assert out[m]["diff"]["point"] == pytest.approx(fn(y, b) - np.mean([fn(y, a) for a in (a1, a2, a3)]))


def test_averaging_happens_inside_each_resample():
    """Three copies of the same pair must give exactly the single-pair result (same draws, same per-resample mean)."""
    y, g, a, b = toy()
    one = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=200, seed=5)
    three = paired_cluster_bootstrap(y, g, [a, a, a], [b, b, b], FNS, n_boot=200, seed=5)
    for m in FNS:
        for k in ("point", "lo", "hi"):
            assert three[m]["diff"][k] == pytest.approx(one[m]["diff"][k], abs=1e-12)


def test_whole_groups_are_resampled():
    """One group holding both classes: every resample is that group, so lo == hi == point."""
    y = np.array([0, 1, 0, 1, 1])
    g = np.array(["only"] * 5)
    a = np.array([0.1, 0.9, 0.6, 0.4, 0.8])
    b = np.array([0.2, 0.3, 0.1, 0.9, 0.7])
    out = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=20, seed=0)
    for m in FNS:
        for side in ("ref", "other", "diff"):
            assert out[m][side]["lo"] == pytest.approx(out[m][side]["point"])
            assert out[m][side]["hi"] == pytest.approx(out[m][side]["point"])
        assert out[m]["n_valid"] == 20


def test_single_class_resamples_are_skipped():
    """Two single-class groups: about half the resamples draw one group twice and are skipped."""
    y = np.array([0, 0, 1, 1])
    g = np.array(["neg", "neg", "pos", "pos"])
    a = np.array([0.1, 0.4, 0.3, 0.9])
    b = np.array([0.2, 0.1, 0.8, 0.7])
    out = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=200, seed=0)
    oracle = cluster_bootstrap_ci(y, a, g, FNS, n_boot=200, seed=0)
    for m in FNS:
        assert 0 < out[m]["n_valid"] < 200
        assert out[m]["n_valid"] == oracle[m]["n_valid"]


def test_no_valid_resample_gives_none():
    y, g, a, b = toy()
    out = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=0, seed=0)
    for m in FNS:
        assert out[m]["n_valid"] == 0
        for side in ("ref", "other", "diff"):
            assert out[m][side]["lo"] is None and out[m][side]["hi"] is None
            assert out[m][side]["point"] is not None


def test_deterministic_and_json_serialisable():
    y, g, a, b = toy()
    first = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=100, seed=11)
    second = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=100, seed=11)
    assert first == second
    json.dumps(first)
    for m in FNS:
        assert type(first[m]["n_valid"]) is int
        for side in ("ref", "other", "diff"):
            for k in ("point", "lo", "hi"):
                assert type(first[m][side][k]) is float


def test_different_seed_changes_the_interval():
    y, g, a, b = toy()
    one = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=100, seed=1)
    two = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=100, seed=2)
    assert one["roc_auc"]["diff"]["lo"] != two["roc_auc"]["diff"]["lo"]


def test_alpha_controls_the_percentiles():
    y, g, a, b = toy()
    wide = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=300, seed=0, alpha=0.05)
    narrow = paired_cluster_bootstrap(y, g, [a], [b], FNS, n_boot=300, seed=0, alpha=0.5)
    assert wide["roc_auc"]["diff"]["lo"] <= narrow["roc_auc"]["diff"]["lo"]
    assert wide["roc_auc"]["diff"]["hi"] >= narrow["roc_auc"]["diff"]["hi"]


@pytest.mark.parametrize("case", ["labels_vs_groups", "empty_ref", "empty_other", "short_ref", "short_other"])
def test_bad_inputs_raise(case):
    y, g, a, b = toy()
    args = {"labels": y, "groups": g, "probs_ref": [a], "probs_other": [b]}
    if case == "labels_vs_groups":
        args["groups"] = g[:-1]
    elif case == "empty_ref":
        args["probs_ref"] = []
    elif case == "empty_other":
        args["probs_other"] = []
    elif case == "short_ref":
        args["probs_ref"] = [a, a[:-1]]
    else:
        args["probs_other"] = [b[:-1]]
    with pytest.raises(ValueError):
        paired_cluster_bootstrap(**args, metric_fns=FNS, n_boot=10, seed=0)


# ---- align_predictions (plumbing) -----------------------------------------------------------

def p(key, label, prob, group="g1"):
    return {"row_key": key, "label": label, "prob": prob, "group_id": group}


def test_align_reorders_to_first_list_order():
    ref = [p("k1", 0, 0.1, "a"), p("k2", 1, 0.2, "b"), p("k3", 0, 0.3, "c")]
    other = [p("k3", 0, 0.9, "c"), p("k1", 0, 0.7, "a"), p("k2", 1, 0.8, "b")]
    labels, groups, probs = align_predictions(ref, other)
    assert labels.tolist() == [0, 1, 0]
    assert groups.tolist() == ["a", "b", "c"]
    assert probs[0].tolist() == [0.1, 0.2, 0.3]
    assert probs[1].tolist() == [0.7, 0.8, 0.9]


def test_align_accepts_more_than_two_lists():
    ref = [p("k1", 0, 0.1), p("k2", 1, 0.2)]
    labels, groups, probs = align_predictions(ref, list(reversed(ref)), ref)
    assert len(probs) == 3
    assert all(x.tolist() == [0.1, 0.2] for x in probs)


def test_align_group_ids_compared_as_strings():
    _, groups, _ = align_predictions([p("k1", 0, 0.1, 15607), p("k2", 1, 0.2, 2)],
                                     [p("k1", 0, 0.1, "15607"), p("k2", 1, 0.2, "2")])
    assert groups.tolist() == ["15607", "2"]


@pytest.mark.parametrize("case", ["dup_ref", "dup_other", "missing", "extra", "label", "group", "one_list", "empty"])
def test_align_raises(case):
    ref = [p("k1", 0, 0.1), p("k2", 1, 0.2)]
    other = [p("k1", 0, 0.3), p("k2", 1, 0.4)]
    if case == "dup_ref":
        ref = ref + [p("k1", 0, 0.5)]
    elif case == "dup_other":
        other = other + [p("k2", 1, 0.5)]
    elif case == "missing":
        other = other[:1]
    elif case == "extra":
        other = other + [p("k3", 0, 0.5)]
    elif case == "label":
        other[1]["label"] = 0
    elif case == "group":
        other[0]["group_id"] = "elsewhere"
    if case == "one_list":
        args = [ref]
    elif case == "empty":
        args = [[], []]
    else:
        args = [ref, other]
    with pytest.raises(ValueError):
        align_predictions(*args)
