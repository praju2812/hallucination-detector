"""Demo example rows (scripts/select_demo_examples.py): the fixed rule, on toy rows and predictions.

Run: python -m pytest tests/test_select_demo_examples.py
"""

import json

import pytest

import scripts.select_demo_examples as sde

THR = 0.10


def row(key, label, prob, source="ragbench_pubmedqa", words=10):
    return {"row_key": key, "label": label, "prob": prob, "source": source,
            "query": f"q {key}", "context": " ".join(["w"] * words), "answer": f"a {key}"}


def toy_rows():
    return [
        # faithful and cleared (label 0, prob < thr): f1 .01, f2 .03, f3 .05, n1 .098 -> index (4-1)//2 = 1 -> f2
        row("f1", 0, 0.01), row("f2", 0, 0.03), row("f3", 0, 0.05),
        # hallucinated and flagged (label 1, prob >= thr): lower-middle of 0.2, 0.5, 0.7, 0.9 -> 0.5
        row("h1", 1, 0.9), row("h2", 1, 0.2), row("h3", 1, 0.7), row("h4", 1, 0.5),
        # missed hallucinations (label 1, prob < thr): median of 0.02, 0.06, 0.094 -> 0.06
        row("m1", 1, 0.02), row("m2", 1, 0.06), row("m3", 1, 0.094),
        # inside the rule-3 margin (|prob - thr| < 0.005): never the borderline pick, but still a rule-1 candidate
        row("n1", 0, 0.098),
        # filtered out: other source, long context
        row("x1", 0, 0.03, source="medhallu"), row("x2", 1, 0.5, words=400),
    ]


def test_picks_follow_the_rule_in_order():
    picks = sde.pick_examples(toy_rows(), THR)
    assert [p["rule"] for p in picks] == [1, 2, 3, 4]
    assert [p["row_key"] for p in picks][:2] == ["f2", "h4"]
    assert picks[2]["row_key"] == "m3"                  # gap 0.006; n1 (gap 0.002) is inside the margin
    assert picks[3]["row_key"] == "m1"                  # m3 already taken: m1 .02, m2 .06 -> index (2-1)//2 = 0


def test_picks_are_distinct_even_when_rules_overlap():
    picks = sde.pick_examples(toy_rows(), THR)
    keys = [p["row_key"] for p in picks]
    assert len(set(keys)) == 4


def test_filters_source_and_word_limit():
    picks = sde.pick_examples(toy_rows(), THR)
    assert all(p["source"] == "ragbench_pubmedqa" for p in picks)
    assert all(len(p["context"].split()) < sde.MAX_CONTEXT_WORDS for p in picks)
    assert "x1" not in [p["row_key"] for p in picks] and "x2" not in [p["row_key"] for p in picks]


def test_median_is_lower_middle_with_row_key_tie_break():
    rows = [row("b", 0, 0.03), row("a", 0, 0.03), row("c", 0, 0.05), row("d", 0, 0.01)]
    # sorted by (prob, key): d .01, a .03, b .03, c .05 -> index (4-1)//2 = 1 -> a
    assert sde.lower_median(rows)["row_key"] == "a"


def test_closest_to_threshold_tie_break_by_row_key():
    rows = [row("z", 0, 0.08), row("y", 1, 0.12)]
    assert sde.closest_to(rows, THR)["row_key"] == "y"


def test_rule_with_no_candidate_raises_clear_error():
    rows = [r for r in toy_rows() if not r["row_key"].startswith("m")]       # no missed hallucination left
    rows = [r for r in rows if r["row_key"] != "h2"]
    with pytest.raises(sde.NoCandidateError) as e:
        sde.pick_examples(rows, THR)
    msg = str(e.value)
    assert "rule 4" in msg and "0 candidates" in msg


def test_no_candidate_does_not_relax_filters():
    rows = [row("f1", 0, 0.01), row("h1", 1, 0.5), row("b1", 0, 0.04), row("m1", 1, 0.05, words=400), row("m2", 1, 0.05, source="medhallu")]
    with pytest.raises(sde.NoCandidateError, match="rule 4"):
        sde.pick_examples(rows, THR)


def test_attach_clean_probs_uses_test_full_predictions():
    full = [{"source": "ragbench_pubmedqa", "group_id": "g1", "answer": "a1", "label": 0},
            {"source": "ragbench_pubmedqa", "group_id": "g2", "answer": "a2", "label": 1},
            {"source": "ragbench_pubmedqa", "group_id": "g3", "answer": "a3", "label": 1}]
    clean = [full[0], full[2]]
    preds = [{"split": "val", "idx": 0, "label": 0, "prob": 0.9},
             {"split": "test_full", "idx": 0, "label": 0, "prob": 0.01, "source": "ragbench_pubmedqa"},
             {"split": "test_full", "idx": 1, "label": 1, "prob": 0.5, "source": "ragbench_pubmedqa"},
             {"split": "test_full", "idx": 2, "label": 1, "prob": 0.7, "source": "ragbench_pubmedqa"}]
    out = sde.attach_clean_probs(clean, full, preds)
    assert [r["prob"] for r in out] == [0.01, 0.7]
    assert [r["answer"] for r in out] == ["a1", "a3"]
    assert all("row_key" in r for r in out)


def test_example_record_fields():
    picks = sde.pick_examples(toy_rows(), THR)
    rec = sde.to_record(picks[1])
    assert set(rec) >= {"rule", "rule_text", "row_key", "source", "label", "label_text", "prob",
                        "question", "context", "response"}
    assert rec["label_text"] == "hallucinated" and rec["response"] == picks[1]["answer"]
    json.dumps(rec)


def test_borderline_rule_skips_rows_inside_the_margin():
    assert sde.BORDERLINE_MARGIN == 0.005
    rows = [row("a", 0, 0.1001), row("b", 1, 0.0975), row("c", 0, 0.106), row("d", 1, 0.093)]
    assert sde.closest_to([r for r in rows if sde.outside_margin(r, THR)], THR)["row_key"] == "c"
    assert sde.outside_margin(row("e", 0, 0.1051), THR) and not sde.outside_margin(row("f", 0, 0.1049), THR)


def test_borderline_rule_with_every_row_inside_the_margin_raises():
    rows = [row("f1", 0, 0.01), row("h1", 1, 0.5), row("b1", 0, 0.099), row("b2", 0, 0.101)]
    with pytest.raises(sde.NoCandidateError, match="rule 3"):
        sde.pick_examples(rows, THR)
