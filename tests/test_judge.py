"""Phase 8 (RQ3): spec for the LLM-judge templates in src/judge.py.

Every test here calls a template, so all of them fail with NotImplementedError until the bodies are written.
The paper-protocol tests are skipped until PAPER_PROMPT and the protocol are supplied.

Run: python -m pytest tests/test_judge.py
"""

import json

import numpy as np
import pytest

import src.judge as judge
from src.judge import (
    VERDICTS,
    build_prompt,
    extra_covidqa_rows,
    judge_metrics,
    judge_score,
    parse_judge_output,
    parse_paper_output,
)
from src.rq1 import assign_row_keys
from scripts.measure_latency import SAMPLE_FIELDS, _hash_order


# ---- toy data -----------------------------------------------------------------------------------

def _clin(source, n, start=0):
    return [{"query": f"q {i}", "context": f"ctx {source} {i}", "answer": f"ans {source} {i}", "label": i % 2,
             "source": source, "task": "qa", "group_id": f"{source}-{i}", "difficulty": None, "category": None}
            for i in range(start, start + n)]


def toy_clinical():
    return _clin("ragbench_pubmedqa", 6) + _clin("ragbench_covidqa", 9) + _clin("medhallu", 4)


def sample_from(rows, keys, source, n, seed):
    """The first n rows of `source` in sha1 order, in latency-sample format (what the sample file holds)."""
    pool = sorted([(k, r) for k, r in zip(keys, rows) if r["source"] == source], key=lambda kr: _hash_order(seed, kr[0]))
    return [{"row_key": k, "source": r["source"], "task": r.get("task"), "group_id": r["group_id"],
             "query": r["query"], "context": r["context"], "answer": r["answer"], "label": r["label"],
             "split_file": "clinical_test"} for k, r in pool[:n]]


# ---- extra_covidqa_rows ---------------------------------------------------------------------------

class TestExtraCovidqaRows:
    def setup_method(self):
        self.rows = toy_clinical()
        self.keys = assign_row_keys(self.rows)
        self.sample = sample_from(self.rows, self.keys, "ragbench_covidqa", 6, 42)

    def test_returns_the_rows_not_in_the_sample(self):
        out = extra_covidqa_rows(self.rows, self.sample, seed=42)
        cov_keys = {k for k, r in zip(self.keys, self.rows) if r["source"] == "ragbench_covidqa"}
        assert len(out) == 3
        assert {r["row_key"] for r in out} == cov_keys - {r["row_key"] for r in self.sample}

    def test_sha1_order_continues_the_sample(self):
        out = extra_covidqa_rows(self.rows, self.sample, seed=42)
        full = sample_from(self.rows, self.keys, "ragbench_covidqa", 9, 42)
        assert [r["row_key"] for r in out] == [r["row_key"] for r in full[6:]]

    def test_sample_format(self):
        out = extra_covidqa_rows(self.rows, self.sample, seed=42)
        for r in out:
            assert set(r) == set(SAMPLE_FIELDS)
            assert r["split_file"] == "clinical_test"
            assert r["source"] == "ragbench_covidqa"

    def test_values_copied_from_the_file_row(self):
        out = extra_covidqa_rows(self.rows, self.sample, seed=42)
        by_key = dict(zip(self.keys, self.rows))
        for r in out:
            src = by_key[r["row_key"]]
            for f in ("query", "context", "answer", "label", "group_id", "task"):
                assert r[f] == src[f]

    def test_other_sources_never_added(self):
        out = extra_covidqa_rows(self.rows, self.sample, seed=42)
        assert all(r["source"] == "ragbench_covidqa" for r in out)

    def test_inputs_not_modified(self):
        before = json.dumps([self.rows, self.sample], sort_keys=True)
        extra_covidqa_rows(self.rows, self.sample, seed=42)
        assert json.dumps([self.rows, self.sample], sort_keys=True) == before

    def test_full_sample_gives_empty_list(self):
        full = sample_from(self.rows, self.keys, "ragbench_covidqa", 9, 42)
        assert extra_covidqa_rows(self.rows, full, seed=42) == []

    def test_sample_key_missing_from_file_raises(self):
        bad = [dict(self.sample[0], row_key="0" * 40 + "#0")] + self.sample[1:]
        with pytest.raises(ValueError):
            extra_covidqa_rows(self.rows, bad, seed=42)

    def test_seed_changes_order_not_set(self):
        # with an empty sample, every CovidQA row comes back, in the given seed's sha1 order
        a = extra_covidqa_rows(self.rows, [], seed=42)
        b = extra_covidqa_rows(self.rows, [], seed=7)
        assert {r["row_key"] for r in a} == {r["row_key"] for r in b}
        assert [r["row_key"] for r in a] == [r["row_key"] for r in sample_from(self.rows, self.keys, "ragbench_covidqa", 9, 42)]
        assert [r["row_key"] for r in b] == [r["row_key"] for r in sample_from(self.rows, self.keys, "ragbench_covidqa", 9, 7)]


# ---- build_prompt -----------------------------------------------------------------------------------

TEMPLATE = "Q: {query}\nC: {context}\nA: {answer}\nVerdict?"
ROW = {"query": "What dose?", "context": "The dose was 5 mg.", "answer": "5 mg.", "label": 0}


class TestBuildPrompt:
    def test_fills_all_placeholders(self):
        assert build_prompt(ROW, TEMPLATE) == "Q: What dose?\nC: The dose was 5 mg.\nA: 5 mg.\nVerdict?"

    def test_text_is_inserted_verbatim(self):
        row = dict(ROW, context="  spaced\n\nlines  ", answer="tab\there")
        out = build_prompt(row, TEMPLATE)
        assert "C:   spaced\n\nlines  \n" in out and "A: tab\there\n" in out

    def test_braces_in_the_data_are_safe(self):
        # str.format would raise or substitute here; the data must be inserted as plain text
        row = dict(ROW, context="a dict {x: 1} and {answer}", answer="{query}")
        out = build_prompt(row, TEMPLATE)
        assert "C: a dict {x: 1} and {answer}\n" in out
        assert "A: {query}\n" in out
        assert out.startswith("Q: What dose?\n")

    def test_template_without_query_is_allowed(self):
        assert build_prompt(ROW, "C: {context}\nA: {answer}") == "C: The dose was 5 mg.\nA: 5 mg."

    def test_none_query_with_query_placeholder_raises(self):
        with pytest.raises(ValueError):
            build_prompt(dict(ROW, query=None), TEMPLATE)

    def test_missing_context_or_answer_placeholder_raises(self):
        with pytest.raises(ValueError):
            build_prompt(ROW, "Q: {query}\nA: {answer}")
        with pytest.raises(ValueError):
            build_prompt(ROW, "Q: {query}\nC: {context}")

    def test_none_template_raises(self):
        with pytest.raises(ValueError):
            build_prompt(ROW, None)

    def test_label_never_in_prompt(self):
        row = dict(ROW, label=1)
        assert build_prompt(row, TEMPLATE) == build_prompt(dict(ROW, label=0), TEMPLATE)


# ---- parse_judge_output -------------------------------------------------------------------------------

class TestParseJudgeOutput:
    def test_valid(self):
        out = parse_judge_output('{"verdict": "hallucinated", "confidence": 85}')
        assert out == {"verdict": "hallucinated", "confidence": 85, "status": "ok", "error": None}

    def test_verdict_case_and_spaces_normalised(self):
        out = parse_judge_output('{"verdict": " Faithful ", "confidence": 90}')
        assert out["verdict"] == "faithful" and out["status"] == "ok"

    def test_integral_float_confidence_accepted(self):
        out = parse_judge_output('{"verdict": "faithful", "confidence": 70.0}')
        assert out["confidence"] == 70 and isinstance(out["confidence"], int)

    def test_bounds_inclusive(self):
        assert parse_judge_output('{"verdict": "faithful", "confidence": 0}')["status"] == "ok"
        assert parse_judge_output('{"verdict": "faithful", "confidence": 100}')["status"] == "ok"

    def test_extra_keys_ignored(self):
        out = parse_judge_output('{"verdict": "faithful", "confidence": 60, "reason": "x"}')
        assert out["status"] == "ok" and set(out) == {"verdict", "confidence", "status", "error"}

    @pytest.mark.parametrize("text", [
        "", "   ", "not json", '{"verdict": "hallucinated", "confidence": 85',      # truncated by num_predict
        "[1, 2]", '"faithful"',
        '{"confidence": 85}', '{"verdict": "faithful"}',
        '{"verdict": "unsure", "confidence": 50}', '{"verdict": 1, "confidence": 50}',
        '{"verdict": "faithful", "confidence": 101}', '{"verdict": "faithful", "confidence": -1}',
        '{"verdict": "faithful", "confidence": 70.5}', '{"verdict": "faithful", "confidence": "80"}',
        '{"verdict": "faithful", "confidence": true}', '{"verdict": "faithful", "confidence": null}',
        '{"verdict": "faithful", "confidence": NaN}',
    ])
    def test_invalid_gives_parse_error_never_raises(self, text):
        out = parse_judge_output(text)
        assert out["status"] == "parse_error"
        assert out["verdict"] is None and out["confidence"] is None
        assert isinstance(out["error"], str) and out["error"]

    def test_none_input_is_parse_error(self):
        assert parse_judge_output(None)["status"] == "parse_error"


# ---- judge_score ------------------------------------------------------------------------------------

class TestJudgeScore:
    def test_signed_confidence(self):
        assert judge_score("hallucinated", 85) == pytest.approx(0.85)
        assert judge_score("faithful", 85) == pytest.approx(0.15)

    def test_endpoints(self):
        assert judge_score("hallucinated", 100) == 1.0
        assert judge_score("faithful", 100) == 0.0
        assert judge_score("hallucinated", 0) == 0.0
        assert judge_score("faithful", 0) == 1.0

    def test_fifty_is_the_middle_for_both(self):
        assert judge_score("hallucinated", 50) == judge_score("faithful", 50) == 0.5

    def test_monotone_in_confidence(self):
        h = [judge_score("hallucinated", c) for c in range(0, 101, 10)]
        f = [judge_score("faithful", c) for c in range(0, 101, 10)]
        assert h == sorted(h) and f == sorted(f, reverse=True)

    def test_plain_float(self):
        assert type(judge_score("faithful", 40)) is float

    @pytest.mark.parametrize("verdict,conf", [("unsure", 50), (None, 50), ("faithful", None), ("faithful", 101),
                                              ("faithful", -5)])
    def test_invalid_raises(self, verdict, conf):
        with pytest.raises(ValueError):
            judge_score(verdict, conf)

    def test_verdicts_constant(self):
        assert set(VERDICTS) == {"hallucinated", "faithful"}


# ---- judge_metrics ---------------------------------------------------------------------------------

def _pred(label, verdict, conf, status="ok", key=None):
    score = None if status != "ok" else (conf / 100 if verdict == "hallucinated" else 1 - conf / 100)
    return {"row_key": key, "label": label, "verdict": verdict if status == "ok" else None,
            "confidence": conf if status == "ok" else None, "score": score, "status": status}


class TestJudgeMetrics:
    def setup_method(self):
        self.preds = [
            _pred(1, "hallucinated", 90), _pred(1, "hallucinated", 60), _pred(1, "faithful", 70),
            _pred(0, "faithful", 95), _pred(0, "faithful", 80), _pred(0, "hallucinated", 55),
            _pred(0, "faithful", 90),
        ]

    def test_keys(self):
        m = judge_metrics(self.preds)
        assert set(m) == {"n", "n_pos", "prevalence", "n_ok", "n_parse_errors", "pr_auc", "roc_auc", "precision",
                          "recall", "f1", "f1_errors_as_wrong", "n_distinct_scores"}

    def test_counts(self):
        m = judge_metrics(self.preds)
        assert (m["n"], m["n_pos"], m["n_ok"], m["n_parse_errors"]) == (7, 3, 7, 0)
        assert m["prevalence"] == pytest.approx(3 / 7)

    def test_ranking_from_score_matches_sklearn(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        m = judge_metrics(self.preds)
        y = np.array([p["label"] for p in self.preds])
        s = np.array([p["score"] for p in self.preds])
        assert m["pr_auc"] == pytest.approx(average_precision_score(y, s))
        assert m["roc_auc"] == pytest.approx(roc_auc_score(y, s))

    def test_f1_from_verdict_not_score(self):
        # verdict hallucinated with confidence 40 -> score 0.4 (< 0.5) but the verdict still counts as positive
        preds = [_pred(1, "hallucinated", 40), _pred(0, "faithful", 90), _pred(1, "faithful", 60),
                 _pred(0, "faithful", 80)]
        m = judge_metrics(preds)
        assert m["precision"] == 1.0 and m["recall"] == 0.5
        assert m["f1"] == pytest.approx(2 / 3)

    def test_verdict_f1_value(self):
        m = judge_metrics(self.preds)
        # TP 2, FP 1, FN 1 -> P 2/3, R 2/3, F1 2/3
        assert (m["precision"], m["recall"], m["f1"]) == pytest.approx((2 / 3, 2 / 3, 2 / 3))

    def test_distinct_scores(self):
        preds = self.preds + [_pred(0, "faithful", 95)]
        assert judge_metrics(preds)["n_distinct_scores"] == 7

    def test_parse_errors_excluded_and_counted(self):
        preds = self.preds + [_pred(1, None, None, status="parse_error"), _pred(0, None, None, status="parse_error")]
        m = judge_metrics(preds)
        clean = judge_metrics(self.preds)
        assert (m["n"], m["n_pos"], m["n_ok"], m["n_parse_errors"]) == (9, 4, 7, 2)
        assert m["prevalence"] == pytest.approx(4 / 9)
        for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "n_distinct_scores"):
            assert m[k] == pytest.approx(clean[k])

    def test_errors_as_wrong(self):
        # error on a positive -> FN; error on a negative -> FP. TP 2, FP 1+1, FN 1+1 -> F1 = 4 / (4 + 2 + 2)
        preds = self.preds + [_pred(1, None, None, status="parse_error"), _pred(0, None, None, status="parse_error")]
        assert judge_metrics(preds)["f1_errors_as_wrong"] == pytest.approx(0.5)

    def test_errors_as_wrong_equals_f1_without_errors(self):
        m = judge_metrics(self.preds)
        assert m["f1_errors_as_wrong"] == pytest.approx(m["f1"])

    def test_single_class_ranking_none(self):
        preds = [_pred(0, "faithful", 90), _pred(0, "hallucinated", 60)]
        m = judge_metrics(preds)
        assert m["pr_auc"] is None and m["roc_auc"] is None
        assert m["prevalence"] == 0.0

    def test_plain_types(self):
        m = judge_metrics(self.preds)
        json.dumps(m)
        assert type(m["n"]) is int and type(m["f1"]) is float

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            judge_metrics([])

    def test_bad_label_raises(self):
        with pytest.raises(ValueError):
            judge_metrics(self.preds + [_pred(2, "faithful", 90)])

    def test_all_parse_errors(self):
        preds = [_pred(1, None, None, status="parse_error"), _pred(0, None, None, status="parse_error")]
        m = judge_metrics(preds)
        assert m["n_ok"] == 0 and m["pr_auc"] is None and m["f1"] is None
        assert m["f1_errors_as_wrong"] == 0.0


# ---- parse_paper_output (protocol not supplied yet) ---------------------------------------------------

@pytest.mark.skipif(judge.PAPER_PROMPT is None, reason="paper prompt and scoring protocol not supplied yet [CHECK]")
class TestParsePaperOutput:
    def test_returns_verdict_and_status(self):
        # Replace with protocol-specific cases once the paper's protocol is supplied.
        out = parse_paper_output("")
        assert set(out) == {"verdict", "status", "error"}
        assert out["status"] in ("ok", "parse_error")
