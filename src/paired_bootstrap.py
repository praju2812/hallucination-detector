"""Paired cluster bootstrap: CIs for the DIFFERENCE between methods scored on the same rows.

Why paired: two methods scored on the same test rows share the same "easy" and "hard" groups. Resampling each
method on its own gives two marginal CIs whose overlap says little about the difference. Drawing ONE set of
groups per resample and scoring every method on it gives a CI for the difference itself.

Used by scripts/report_paired_bootstrap.py. Spec: tests/test_paired_bootstrap.py.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


# ---- alignment (plumbing) ------------------------------------------------------------------

def align_predictions(*pred_lists: list[dict]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Put two or more prediction lists for the SAME rows into one row order (the first list's).

    Input: two or more lists of prediction dicts, each with row_key, label, group_id, prob.
    Output: (labels int array, groups str array, [probs float array per input list]), all in the first list's order.
    Raises ValueError if fewer than two lists, a list is empty, a row_key repeats within a list, the key sets differ,
    or a row's label or group_id differs between lists (group_id compared as str).
    """
    if len(pred_lists) < 2:
        raise ValueError("align_predictions needs at least two prediction lists")
    indexed = []
    for i, preds in enumerate(pred_lists):
        if not preds:
            raise ValueError(f"prediction list {i} is empty")
        by_key = {}
        for q in preds:
            k = q["row_key"]
            if k in by_key:
                raise ValueError(f"prediction list {i}: duplicate row_key {k}")
            by_key[k] = q
        indexed.append(by_key)

    order = [q["row_key"] for q in pred_lists[0]]
    first = indexed[0]
    for i, by_key in enumerate(indexed[1:], start=1):
        if by_key.keys() != first.keys():
            only_first = len(first.keys() - by_key.keys())
            only_this = len(by_key.keys() - first.keys())
            raise ValueError(f"prediction list {i}: row keys differ from list 0 "
                             f"({only_first} only in list 0, {only_this} only in list {i})")
        for k in order:
            a, b = first[k], by_key[k]
            if int(a["label"]) != int(b["label"]):
                raise ValueError(f"prediction list {i}: row {k} label {b['label']} != {a['label']} in list 0")
            if str(a["group_id"]) != str(b["group_id"]):
                raise ValueError(f"prediction list {i}: row {k} group_id {b['group_id']} != {a['group_id']} in list 0")

    labels = np.array([int(first[k]["label"]) for k in order])
    groups = np.array([str(first[k]["group_id"]) for k in order])
    probs = [np.array([float(by_key[k]["prob"]) for k in order]) for by_key in indexed]
    return labels, groups, probs


# ---- the paired bootstrap ---------------------------------------------------------------------------

def paired_cluster_bootstrap(labels: np.ndarray, groups: np.ndarray,
                             probs_ref: list[np.ndarray], probs_other: list[np.ndarray],
                             metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]],
                             n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict[str, dict]:
    """Percentile CI for  mean_i metric(probs_other[i]) - mean_j metric(probs_ref[j]),  resampling group_id clusters.

    Inputs:
        labels, groups: aligned 1-D arrays, one entry per row (use align_predictions first).
        probs_ref, probs_other: non-empty LISTS of score arrays, each aligned with labels.
            One seed vs one seed:     probs_ref = [g_seed42],             probs_other = [gc_seed42]
            Seed-averaged summary:    probs_ref = [g42, g43, g44],        probs_other = [gc42, gc43, gc44]
            NLI against G seeds:      probs_ref = [g42, g43, g44],        probs_other = [nli]
        metric_fns: name -> f(labels, probs) -> float (here PR-AUC and AUROC).
        n_boot, seed (for np.random.default_rng), alpha (0.05 -> 95% CI).
    Output (plain Python floats/ints, JSON-serialisable):
        {name: {"ref":   {"point", "lo", "hi"},     # mean over the ref list
                "other": {"point", "lo", "hi"},     # mean over the other list
                "diff":  {"point", "lo", "hi"},     # other minus ref
                "n_valid": int}}
        point = on the original rows; lo/hi = alpha/2 and 1 - alpha/2 percentiles of the resampled values.
    Rules:
        - SAME draw convention as src.rq1.cluster_bootstrap_ci (the tests compare against it): one generator from
          `seed`; per resample draw len(unique groups) groups from np.unique(groups) with replacement and take all
          rows of each drawn group.
        - The pairing: ONE draw per resample, used for every array in BOTH lists and for every metric.
        - The resampled diff is computed inside each resample (mean of other minus mean of ref on that resample),
          NOT as other's percentile minus ref's percentile.
        - A resample whose labels are all one class is skipped for everything; n_valid counts the rest.
        - n_valid == 0 -> every lo and hi is None (points are still reported).
    Raises ValueError if labels and groups differ in length, either list is empty, or any score array's length
    differs from len(labels).
    """
    # 1. validate the inputs
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(labels) != len(groups):
        raise ValueError("labels and groups must have the same length")
    if not probs_ref or not probs_other:
        raise ValueError("probs_ref and probs_other must be non-empty lists")
    probs_ref = [np.asarray(p, dtype=float) for p in probs_ref]
    probs_other = [np.asarray(p, dtype=float) for p in probs_other]
    if any(len(p) != len(labels) for p in probs_ref + probs_other):
        raise ValueError("every score array must have one entry per row")

    # 2. each group's row indices, exactly as cluster_bootstrap_ci builds them
    unique_groups = np.unique(groups)
    group_to_indices = {g: np.where(groups == g)[0] for g in unique_groups}

    def side_mean(fn, y, arrays, idx=None):
        """Mean of the metric over one side's score arrays (optionally on resampled rows)."""
        return float(np.mean([fn(y, p if idx is None else p[idx]) for p in arrays]))

    # 3. point estimates on the original rows
    points = {}
    for name, fn in metric_fns.items():
        r, o = side_mean(fn, labels, probs_ref), side_mean(fn, labels, probs_other)
        points[name] = {"ref": r, "other": o, "diff": o - r}

    # 4. the resampling loop: one generator, ONE draw per round shared by every array and metric
    rng = np.random.default_rng(seed)
    stored = {name: {"ref": [], "other": [], "diff": []} for name in metric_fns}
    for _ in range(n_boot):
        drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_indices[g] for g in drawn])
        y = labels[idx]
        if len(np.unique(y)) < 2:          # single-class round: skipped for everything
            continue
        for name, fn in metric_fns.items():
            r, o = side_mean(fn, y, probs_ref, idx), side_mean(fn, y, probs_other, idx)
            stored[name]["ref"].append(r)
            stored[name]["other"].append(o)
            stored[name]["diff"].append(o - r)   # the difference within this round, not of percentiles

    # 5. percentile intervals; None when no round was kept
    def interval(point, values):
        if not values:
            return {"point": float(point), "lo": None, "hi": None}
        return {"point": float(point),
                "lo": float(np.percentile(values, 100 * (alpha / 2))),
                "hi": float(np.percentile(values, 100 * (1 - alpha / 2)))}

    return {name: {side: interval(points[name][side], stored[name][side]) for side in ("ref", "other", "diff")}
                  | {"n_valid": len(stored[name]["diff"])} for name in metric_fns}
