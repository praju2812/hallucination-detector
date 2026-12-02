"""Phase 8 (RQ3): plumbing for the LLM judge (scripts/score_judge.py, scripts/report_judge.py).

No Ollama call is made: a fake client stands in for the server, and the src/judge.py templates are replaced by
simple stand-ins, so these tests pass before the template bodies are written.

Run: python -m pytest tests/test_judge_plumbing.py
"""

import io
import json
import os

import pytest

import scripts.report_judge as rj
import scripts.score_judge as sj
from src.rq1 import assign_row_keys
from utils.io import read_jsonl, write_jsonl


# ---- stand-ins for the templates ---------------------------------------------------------------------

def fake_build_prompt(row, template):
    if template is None:
        raise ValueError("no template")
    return template.replace("{context}", row["context"]).replace("{answer}", row["answer"])


def fake_parse(text):
    try:
        d = json.loads(text)
        return {"verdict": d["verdict"], "confidence": int(d["confidence"]), "status": "ok", "error": None}
    except Exception as e:  # noqa: BLE001
        return {"verdict": None, "confidence": None, "status": "parse_error", "error": str(e)}


def fake_score(verdict, confidence):
    return confidence / 100 if verdict == "hallucinated" else 1 - confidence / 100


def fake_extra(clinical_rows, sample_rows, seed):
    keys = assign_row_keys(clinical_rows)
    have = {r["row_key"] for r in sample_rows}
    return [{"row_key": k, "source": r["source"], "task": r["task"], "group_id": r["group_id"], "query": r["query"],
             "context": r["context"], "answer": r["answer"], "label": r["label"], "split_file": "clinical_test"}
            for k, r in zip(keys, clinical_rows) if r["source"] == "ragbench_covidqa" and k not in have]


@pytest.fixture
def stubs(monkeypatch):
    monkeypatch.setattr(sj, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(sj, "parse_judge_output", fake_parse)
    monkeypatch.setattr(sj, "judge_score", fake_score)
    monkeypatch.setattr(sj, "extra_covidqa_rows", fake_extra)
    monkeypatch.setattr(sj._judge, "JUDGE_PROMPT", "C: {context}\nA: {answer}")


# ---- toy data -------------------------------------------------------------------------------------------

def _row(source, task, i, label):
    return {"query": f"q {i}", "context": f"ctx {source} {i}", "answer": f"ans {source} {i}", "label": label,
            "source": source, "task": task, "group_id": f"{source}-{i}", "difficulty": None, "category": None}


def toy_clinical():
    rows = []
    for s, n in (("ragbench_pubmedqa", 4), ("ragbench_covidqa", 5), ("medhallu", 4)):
        rows += [_row(s, "qa", i, i % 2) for i in range(n)]
    return rows


def toy_general():
    return [_row("ragtruth", "qa", i, i % 2) for i in range(4)] + [_row("ragtruth", "summary", i + 4, i % 2) for i in range(4)]


def toy_sample(general, clinical):
    out = []
    for split_file, rows, drop_covid in (("general_test", general, 0), ("clinical_test", clinical, 2)):
        keys = assign_row_keys(rows)
        cov = [k for k, r in zip(keys, rows) if r["source"] == "ragbench_covidqa"]
        skip = set(cov[-drop_covid:]) if drop_covid else set()
        for k, r in zip(keys, rows):
            if k in skip:
                continue
            out.append({"row_key": k, "source": r["source"], "task": r["task"], "group_id": r["group_id"],
                        "query": r["query"], "context": r["context"], "answer": r["answer"], "label": r["label"],
                        "split_file": split_file})
    return out


@pytest.fixture
def files(tmp_path):
    general, clinical = toy_general(), toy_clinical()
    gp, cp, sp = tmp_path / "general.jsonl", tmp_path / "clinical.jsonl", tmp_path / "sample.jsonl"
    write_jsonl(general, str(gp))
    write_jsonl(clinical, str(cp))
    write_jsonl([{"_header": {"seed": 42}}] + toy_sample(general, clinical), str(sp))
    return {"general": str(gp), "clinical": str(cp), "sample": str(sp), "dir": tmp_path,
            "general_rows": general, "clinical_rows": clinical}


# ---- fake Ollama ----------------------------------------------------------------------------------------

class FakeClient:
    """Answers like Ollama /api/generate. `answers` maps a substring of the prompt to the response text."""

    def __init__(self, answers=None, fail_after=None, prompt_eval_count=100, done_reason="stop"):
        self.answers = answers or {}
        self.calls = []
        self.fail_after = fail_after
        self.prompt_eval_count = prompt_eval_count
        self.done_reason = done_reason

    def version(self):
        return "0.0-test"

    def model_info(self, model):
        return {"model": model, "digest": "sha256:" + "a" * 64, "details": {"quantization_level": "Q4_K_M"},
                "template": "{{ .Prompt }}", "system": None, "modelfile_parameters": None}

    def generate(self, model, prompt, options, fmt, keep_alive):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise KeyboardInterrupt
        self.calls.append(prompt)
        text = next((v for k, v in self.answers.items() if k in prompt), '{"verdict": "faithful", "confidence": 80}')
        return {"response": text, "done_reason": self.done_reason, "total_duration": 2_000_000_000,
                "load_duration": 1_000_000, "prompt_eval_count": self.prompt_eval_count,
                "prompt_eval_duration": 1_500_000_000, "eval_count": 12, "eval_duration": 400_000_000}


# ---- subset -----------------------------------------------------------------------------------------------

class TestSubset:
    def test_sample_plus_missing_covidqa(self, stubs, files):
        sample = read_jsonl(files["sample"])[1:]
        sub = sj.build_judge_subset(sample, files["clinical_rows"], seed=42)
        assert sub[:len(sample)] == sample
        assert len(sub) == len(sample) + 2
        assert all(r["source"] == "ragbench_covidqa" for r in sub[len(sample):])

    def test_duplicate_key_raises(self, stubs, files):
        sample = read_jsonl(files["sample"])[1:]
        with pytest.raises(ValueError):
            sj.build_judge_subset(sample + sample[:1], files["clinical_rows"], seed=42)

    def test_covidqa_not_fully_covered_raises(self, monkeypatch, stubs, files):
        monkeypatch.setattr(sj, "extra_covidqa_rows", lambda c, s, seed: [])
        sample = read_jsonl(files["sample"])[1:]
        with pytest.raises(ValueError):
            sj.build_judge_subset(sample, files["clinical_rows"], seed=42)

    def test_written_once_and_reused(self, stubs, files):
        path = str(files["dir"] / "judge" / "subset.jsonl")
        rows, info = sj.load_or_create_subset(path, files["sample"], files["clinical"], 42)
        assert info["created"] and os.path.exists(path)
        mtime = os.path.getmtime(path)
        rows2, info2 = sj.load_or_create_subset(path, files["sample"], files["clinical"], 42)
        assert not info2["created"] and rows2 == rows and os.path.getmtime(path) == mtime
        assert info2["n_rows"] == len(rows) and info2["sample_sha1"] == sj.sha1_file(files["sample"])

    def test_changed_sample_refused(self, stubs, files):
        path = str(files["dir"] / "judge" / "subset.jsonl")
        sj.load_or_create_subset(path, files["sample"], files["clinical"], 42)
        with open(files["sample"], "a") as f:
            f.write("\n")
        with pytest.raises(ValueError):
            sj.load_or_create_subset(path, files["sample"], files["clinical"], 42)

    def test_pass_rows(self, stubs, files):
        sample = read_jsonl(files["sample"])[1:]
        sub = sj.build_judge_subset(sample, files["clinical_rows"], seed=42)
        assert sj.pass_rows(sub, "main", 42) == sub
        assert sj.pass_rows(sub, "paper", 42) == [r for r in sub if r["source"] == "medhallu"]
        det = sj.pass_rows(sub, "determinism", 42, n_det=5)
        assert len(det) == 5 and det == sj.pass_rows(sub, "determinism", 42, n_det=5)
        assert {r["row_key"] for r in det} <= {r["row_key"] for r in sub}


# ---- pass config ----------------------------------------------------------------------------------------

class TestPassConfig:
    def test_main_refuses_without_prompt(self, monkeypatch):
        monkeypatch.setattr(sj._judge, "JUDGE_PROMPT", None)
        with pytest.raises(SystemExit):
            sj.pass_config("main")

    def test_paper_refuses_without_prompt(self, monkeypatch):
        monkeypatch.setattr(sj._judge, "PAPER_PROMPT", None)
        with pytest.raises(SystemExit):
            sj.pass_config("paper")

    def test_main_settings(self, stubs):
        cfg = sj.pass_config("main")
        assert cfg["options"]["temperature"] == 0 and cfg["options"]["num_ctx"] >= 8192
        assert cfg["format"]["properties"]["verdict"]["enum"] == ["hallucinated", "faithful"]
        assert cfg["prompt_sha1"] == sj.sha1_text(cfg["prompt"])

    def test_determinism_uses_the_main_prompt(self, stubs):
        a, b = sj.pass_config("main"), sj.pass_config("determinism")
        assert (a["prompt"], a["options"], a["format"]) == (b["prompt"], b["options"], b["format"])


# ---- resumable predictions file -------------------------------------------------------------------------

HEADER = {"pass": "main", "model": "m", "digest": "d", "prompt_sha1": "p", "options": {"t": 0}, "format": None,
          "keep_alive": -1, "subset_sha1": "s", "ollama_version": "v"}


class TestResumeFile:
    def test_new_file_gets_header(self, tmp_path):
        path = str(tmp_path / "p.jsonl")
        assert sj.open_predictions(path, HEADER) == []
        assert read_jsonl(path)[0] == {"_header": HEADER}

    def test_resume_returns_records(self, tmp_path):
        path = str(tmp_path / "p.jsonl")
        sj.open_predictions(path, HEADER)
        with open(path, "a") as f:
            sj.append_record(f, {"row_key": "a#0"})
            sj.append_record(f, {"row_key": "b#0"})
        assert [r["row_key"] for r in sj.open_predictions(path, HEADER)] == ["a#0", "b#0"]

    @pytest.mark.parametrize("field", sorted(sj.HEADER_MATCH_KEYS))
    def test_header_mismatch_refused(self, tmp_path, field):
        path = str(tmp_path / "p.jsonl")
        sj.open_predictions(path, HEADER)
        with pytest.raises(ValueError, match=field):
            sj.open_predictions(path, {**HEADER, field: "changed"})

    def test_non_match_fields_may_change(self, tmp_path):
        path = str(tmp_path / "p.jsonl")
        sj.open_predictions(path, {**HEADER, "git_sha": "abc"})
        assert sj.open_predictions(path, {**HEADER, "git_sha": "def"}) == []

    def test_truncated_last_line_dropped(self, tmp_path, capsys):
        path = str(tmp_path / "p.jsonl")
        sj.open_predictions(path, HEADER)
        with open(path, "a") as f:
            sj.append_record(f, {"row_key": "a#0"})
            f.write('{"row_key": "b#0", "sta')                 # killed mid-write
        recs = sj.open_predictions(path, HEADER)
        assert [r["row_key"] for r in recs] == ["a#0"]
        assert open(path).read().endswith("\n")
        assert len(read_jsonl(path)) == 2
        assert "truncated" in capsys.readouterr().err

    def test_bad_line_in_the_middle_raises(self, tmp_path):
        path = str(tmp_path / "p.jsonl")
        sj.open_predictions(path, HEADER)
        with open(path, "a") as f:
            f.write("garbage\n")
            sj.append_record(f, {"row_key": "a#0"})
        with pytest.raises(ValueError):
            sj.open_predictions(path, HEADER)

    def test_duplicate_keys_raise(self, tmp_path):
        path = str(tmp_path / "p.jsonl")
        sj.open_predictions(path, HEADER)
        with open(path, "a") as f:
            sj.append_record(f, {"row_key": "a#0"})
            sj.append_record(f, {"row_key": "a#0"})
        with pytest.raises(ValueError):
            sj.open_predictions(path, HEADER)


# ---- the scoring loop -----------------------------------------------------------------------------------

def _subset(files):
    sample = read_jsonl(files["sample"])[1:]
    return sj.build_judge_subset(sample, files["clinical_rows"], seed=42)


class TestScoreRows:
    def test_scores_every_row_once(self, stubs, files):
        sub = _subset(files)
        cfg = sj.pass_config("main")
        path = str(files["dir"] / "pred.jsonl")
        client = FakeClient(answers={sub[0]["context"]: '{"verdict": "hallucinated", "confidence": 90}'})
        n = sj.score_rows(client, "m", sub, "main", cfg, path, HEADER, warmup=2)
        recs = read_jsonl(path)[1:]
        assert n == len(sub) and [r["row_key"] for r in recs] == [r["row_key"] for r in sub]
        assert len(client.calls) == len(sub) + 2                # warm-up calls are not recorded
        assert recs[0]["verdict"] == "hallucinated" and recs[0]["score"] == pytest.approx(0.9)
        assert recs[1]["score"] == pytest.approx(0.2)

    def test_record_fields(self, stubs, files):
        sub = _subset(files)
        path = str(files["dir"] / "pred.jsonl")
        sj.score_rows(FakeClient(), "m", sub[:1], "main", sj.pass_config("main"), path, HEADER, warmup=0)
        rec = read_jsonl(path)[1]
        for k in ("row_key", "source", "task", "group_id", "label", "pass", "status", "verdict", "confidence",
                  "score", "raw_response", "error", "client_seconds", "total_duration_s", "load_duration_s",
                  "prompt_eval_duration_s", "eval_duration_s", "prompt_eval_count", "eval_count", "done_reason",
                  "truncated_input", "output_truncated", "session", "started_utc"):
            assert k in rec, k
        assert rec["total_duration_s"] == pytest.approx(2.0) and rec["client_seconds"] >= 0
        assert rec["truncated_input"] is False and rec["output_truncated"] is False

    def test_resume_after_interrupt(self, stubs, files):
        sub = _subset(files)
        cfg = sj.pass_config("main")
        path = str(files["dir"] / "pred.jsonl")
        with pytest.raises(KeyboardInterrupt):
            sj.score_rows(FakeClient(fail_after=1 + 4), "m", sub, "main", cfg, path, HEADER, warmup=1)
        assert len(read_jsonl(path)) == 1 + 4
        client = FakeClient()
        sj.score_rows(client, "m", sub, "main", cfg, path, HEADER, warmup=1)
        recs = read_jsonl(path)[1:]
        assert [r["row_key"] for r in recs] == [r["row_key"] for r in sub]
        assert len(client.calls) == 1 + len(sub) - 4
        assert {r["session"] for r in recs} == {0, 1}

    def test_complete_run_makes_no_calls(self, stubs, files):
        sub = _subset(files)
        cfg = sj.pass_config("main")
        path = str(files["dir"] / "pred.jsonl")
        sj.score_rows(FakeClient(), "m", sub, "main", cfg, path, HEADER, warmup=1)
        client = FakeClient()
        assert sj.score_rows(client, "m", sub, "main", cfg, path, HEADER, warmup=1) == 0
        assert client.calls == []

    def test_limit(self, stubs, files):
        sub = _subset(files)
        path = str(files["dir"] / "pred.jsonl")
        sj.score_rows(FakeClient(), "m", sub, "main", sj.pass_config("main"), path, HEADER, warmup=0, limit=3)
        assert len(read_jsonl(path)) == 1 + 3

    def test_parse_error_recorded_not_retried(self, stubs, files):
        sub = _subset(files)
        path = str(files["dir"] / "pred.jsonl")
        client = FakeClient(answers={sub[0]["context"]: '{"verdict": "hallu'}, done_reason="length")
        sj.score_rows(client, "m", sub[:1], "main", sj.pass_config("main"), path, HEADER, warmup=0)
        rec = read_jsonl(path)[1]
        assert rec["status"] == "parse_error" and rec["score"] is None and rec["output_truncated"] is True
        assert len(client.calls) == 1

    def test_truncated_input_flagged(self, stubs, files):
        sub = _subset(files)
        cfg = sj.pass_config("main")
        path = str(files["dir"] / "pred.jsonl")
        limit = cfg["options"]["num_ctx"] - cfg["options"]["num_predict"]
        sj.score_rows(FakeClient(prompt_eval_count=limit), "m", sub[:1], "main", cfg, path, HEADER, warmup=0)
        assert read_jsonl(path)[1]["truncated_input"] is True

    def test_rows_outside_the_pass_refused(self, stubs, files):
        sub = _subset(files)
        cfg = sj.pass_config("main")
        path = str(files["dir"] / "pred.jsonl")
        sj.open_predictions(path, HEADER)
        with open(path, "a") as f:
            sj.append_record(f, {"row_key": "zzz#0"})
        with pytest.raises(ValueError):
            sj.score_rows(FakeClient(), "m", sub, "main", cfg, path, HEADER, warmup=0)


# ---- preflight and the HTTP client ----------------------------------------------------------------------

class TestPreflight:
    def test_long_prompt_refused(self, stubs, files):
        sub = _subset(files)
        cfg = sj.pass_config("main")
        long_row = dict(sub[0], context="word " * (cfg["options"]["num_ctx"] * 2))
        with pytest.raises(SystemExit):
            sj.check_prompt_lengths([long_row], cfg)

    def test_normal_prompts_pass(self, stubs, files):
        out = sj.check_prompt_lengths(_subset(files), sj.pass_config("main"))
        assert out["max_chars"] > 0 and out["max_est_tokens"] < out["limit"]


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestOllamaClient:
    def test_generate_payload(self):
        seen = {}

        def opener(req, timeout):
            seen["url"], seen["body"], seen["timeout"] = req.full_url, json.loads(req.data), timeout
            return _Resp(json.dumps({"response": "{}", "done": True}).encode())

        c = sj.OllamaClient("http://h:1", timeout=9, opener=opener)
        c.generate("qwen2.5:14b", "hello", {"temperature": 0}, {"type": "object"}, -1)
        assert seen["url"] == "http://h:1/api/generate" and seen["timeout"] == 9
        assert seen["body"] == {"model": "qwen2.5:14b", "prompt": "hello", "stream": False,
                                "options": {"temperature": 0}, "format": {"type": "object"}, "keep_alive": -1}

    def test_no_format_key_when_none(self):
        seen = {}

        def opener(req, timeout):
            seen["body"] = json.loads(req.data)
            return _Resp(b'{"response": "x"}')

        sj.OllamaClient("http://h:1", opener=opener).generate("m", "p", {}, None, -1)
        assert "format" not in seen["body"]

    def test_model_info_full_digest(self):
        def opener(req, timeout):
            if req.full_url.endswith("/api/tags"):
                return _Resp(json.dumps({"models": [{"name": "qwen2.5:14b", "digest": "abc123"}]}).encode())
            return _Resp(json.dumps({"details": {"quantization_level": "Q4_K_M"}, "template": "T",
                                     "parameters": "stop x", "model_info": {"general.architecture": "qwen2"}}).encode())

        info = sj.OllamaClient("http://h:1", opener=opener).model_info("qwen2.5:14b")
        assert info["digest"] == "abc123" and info["details"]["quantization_level"] == "Q4_K_M"
        assert info["template"] == "T" and info["modelfile_parameters"] == "stop x"

    def test_missing_model_raises(self):
        opener = lambda req, timeout: _Resp(b'{"models": []}')
        with pytest.raises(SystemExit):
            sj.OllamaClient("http://h:1", opener=opener).model_info("qwen2.5:14b")


# ---- report: same rows for every method --------------------------------------------------------------

def _p(key, label, group, prob=0.5):
    return {"row_key": key, "label": label, "group_id": group, "prob": prob}


class TestCoverage:
    def setup_method(self):
        self.subset = [{"row_key": "a#0", "label": 1, "group_id": "g1"}, {"row_key": "b#0", "label": 0, "group_id": "g2"}]

    def test_restricts_to_subset_order(self):
        preds = {"b#0": _p("b#0", 0, "g2"), "a#0": _p("a#0", 1, "g1"), "c#0": _p("c#0", 0, "g3")}
        out = rj.restrict_to_subset(self.subset, preds, "nli")
        assert [p["row_key"] for p in out] == ["a#0", "b#0"]

    def test_missing_key_raises(self):
        with pytest.raises(ValueError, match="nli"):
            rj.restrict_to_subset(self.subset, {"a#0": _p("a#0", 1, "g1")}, "nli")

    def test_label_mismatch_raises(self):
        preds = {"a#0": _p("a#0", 0, "g1"), "b#0": _p("b#0", 0, "g2")}
        with pytest.raises(ValueError, match="label"):
            rj.restrict_to_subset(self.subset, preds, "g")

    def test_group_mismatch_raises(self):
        preds = {"a#0": _p("a#0", 1, "gX"), "b#0": _p("b#0", 0, "g2")}
        with pytest.raises(ValueError, match="group_id"):
            rj.restrict_to_subset(self.subset, preds, "g")

    def test_exact_refuses_extra_keys(self):
        preds = {"a#0": _p("a#0", 1, "g1"), "b#0": _p("b#0", 0, "g2"), "c#0": _p("c#0", 0, "g3")}
        with pytest.raises(ValueError, match="judge"):
            rj.restrict_to_subset(self.subset, preds, "judge", exact=True)


class TestGRagtruthJoin:
    def test_idx_mapped_to_row_key(self):
        general = toy_general() + [_row("halueval", "qa", 99, 0)]
        keys = assign_row_keys(general)
        preds = [{"split": "test", "source": "ragtruth", "idx": i, "group_id": general[i]["group_id"],
                  "label": general[i]["label"], "prob": 0.1 * i} for i in range(8)]
        preds.append({"split": "test", "source": "halueval", "idx": 8, "group_id": "halueval-99", "label": 0, "prob": 0})
        out = rj.g_ragtruth_by_key(preds, general)
        assert set(out) == set(keys[:8])
        assert out[keys[3]]["prob"] == pytest.approx(0.3)

    def test_mismatch_raises(self):
        general = toy_general()
        preds = [{"split": "test", "source": "ragtruth", "idx": 0, "group_id": "other", "label": 0, "prob": 0.1}]
        with pytest.raises(ValueError):
            rj.g_ragtruth_by_key(preds, general)


class TestLatencyOutput:
    def test_shape_matches_g_latency_file(self):
        recs = [{"row_key": f"{i}#0", "source": "medhallu" if i % 2 else "ragtruth", "task": "qa",
                 "client_seconds": 1.0 + i, "load_duration_s": 0.0, "prompt_eval_count": 10, "eval_count": 5,
                 "total_duration_s": 1.0, "prompt_eval_duration_s": 0.5, "eval_duration_s": 0.4, "status": "ok"}
                for i in range(6)]
        out = rj.judge_latency(recs, {r["row_key"] for r in recs[:4]})
        assert out["summary"]["pooled"]["n"] == 4
        assert set(out["summary"]) == {"pooled", "per_source", "per_task", "p95_method"}
        assert out["n_cold"] == 0


# ---- C and G+C on the judge rows; judge in the paired bootstrap (secondary) ---------------------------------

import numpy as np  # noqa: E402

from scripts.report_paired_bootstrap import METRICS as BOOT_METRICS  # noqa: E402
from scripts.report_paired_bootstrap import PRIMARY  # noqa: E402

SEEDS = (42, 43, 44)
BOOT_SOURCES = ("ragtruth", "ragbench_pubmedqa", "ragbench_covidqa", "medhallu")


def toy_subset():
    """10 rows per source (RAGTruth split 5 QA / 5 Summary), labels alternate, groups of 2 rows."""
    rows = []
    for s in BOOT_SOURCES:
        for i in range(10):
            task = ("qa" if i < 5 else "summary") if s == "ragtruth" else "qa"
            rows.append({"row_key": f"{s}-{i}#0", "source": s, "task": task, "group_id": f"{s}-g{i // 2}",
                         "label": i % 2})
    return rows


def toy_preds(subset, seed, offset=0.0):
    rng = np.random.default_rng(seed)
    return [{**{k: r[k] for k in ("row_key", "source", "task", "group_id", "label")},
             "prob": float(np.clip(0.3 * r["label"] + rng.uniform(0, 0.7) + offset, 0, 1))} for r in subset]


def toy_judge(subset):
    out = []
    for i, r in enumerate(subset):
        conf = (80, 90, 95, 100)[i % 4]
        verdict = "hallucinated" if (r["label"] == 1) != (i % 7 == 0) else "faithful"
        score = conf / 100 if verdict == "hallucinated" else 1 - conf / 100
        out.append({**{k: r[k] for k in ("row_key", "source", "task", "group_id", "label")},
                    "status": "ok", "verdict": verdict, "confidence": conf, "score": score})
    return out


def toy_trained(subset):
    """{"g" | "c" | "gc": {run: {"seed", "threshold", "preds"}}}: three seeds each, different scores."""
    out = {}
    for k, (key, thr) in enumerate((("g", 0.2), ("c", 0.1), ("gc", 0.15))):
        out[key] = {f"run_seed{s}_{key}": {"seed": s, "threshold": thr, "preds": toy_preds(subset, s + 10 * k, 0.01 * k)}
                    for s in SEEDS}
    return out


class TestSupervisedByKey:
    """C and G+C: clinical rows come from test_full by row key (clean rows only), RAGTruth from the test split."""

    def setup_method(self):
        self.full = toy_clinical()
        self.full_keys = assign_row_keys(self.full)
        self.clean = [r for i, r in enumerate(self.full) if i % 3 != 0]       # drop some rows, as overlap removal does
        self.general = toy_general()
        self.gen_keys = assign_row_keys(self.general)
        self.preds = ([{"split": "test_full", "idx": i, "source": r["source"], "group_id": r["group_id"],
                        "label": r["label"], "prob": 0.01 * i, "row_key": k}
                       for i, (r, k) in enumerate(zip(self.full, self.full_keys))]
                      + [{"split": "test", "idx": i, "source": r["source"], "group_id": r["group_id"],
                          "label": r["label"], "prob": 0.5 + 0.01 * i, "row_key": k}
                         for i, (r, k) in enumerate(zip(self.general, self.gen_keys))]
                      + [{"split": "val", "idx": 0, "source": "ragtruth", "group_id": "v", "label": 0, "prob": 0.9,
                          "row_key": "val#0"}])

    def test_clean_clinical_plus_ragtruth_test(self):
        out = rj.supervised_by_key(self.preds, self.clean)
        want = set(assign_row_keys(self.clean)) | set(self.gen_keys)
        assert set(out) == want
        assert "val#0" not in out

    def test_clinical_probs_come_from_test_full(self):
        out = rj.supervised_by_key(self.preds, self.clean)
        k = self.full_keys[1]
        assert out[k]["prob"] == pytest.approx(0.01)

    def test_rows_removed_from_clean_are_absent(self):
        out = rj.supervised_by_key(self.preds, self.clean)
        assert self.full_keys[0] not in out

    def test_coverage_assertion_names_the_run(self):
        out = rj.supervised_by_key(self.preds, self.clean)
        subset = [{"row_key": self.full_keys[0], "label": self.full[0]["label"], "group_id": self.full[0]["group_id"]}]
        with pytest.raises(ValueError, match="C run_seed42"):
            rj.restrict_to_subset(subset, out, "C run_seed42")


class TestCompareMethodsWithCAndGC:
    def setup_method(self):
        self.subset = toy_subset()
        self.trained = toy_trained(self.subset)
        self.nli = toy_preds(self.subset, 99)
        self.out = rj.compare_methods(self.subset, toy_judge(self.subset), self.nli, 0.3, self.trained)

    def test_blocks_for_every_trained_experiment(self):
        for b in self.out.values():
            for key in ("g", "c", "gc"):
                assert set(b[key]["per_seed"]) == set(self.trained[key])
                assert b[key]["spread"]["roc_auc"]["mean"] is not None

    def test_f1_uses_each_runs_own_threshold(self):
        for key, thr in (("g", 0.2), ("c", 0.1), ("gc", 0.15)):
            for s in self.out["ragtruth"][key]["per_seed"].values():
                assert s["threshold"] == thr

    def test_c_values_match_subset_metrics(self):
        from src.rq1 import subset_metrics
        run = "run_seed43_c"
        rows = [p for p in self.trained["c"][run]["preds"] if p["source"] == "ragbench_pubmedqa"]
        want = subset_metrics(rows, 0.1, 0.1)
        got = self.out["ragbench_pubmedqa"]["c"]["per_seed"][run]
        assert got["roc_auc"] == pytest.approx(want["roc_auc"])
        assert got["f1"] == pytest.approx(want["at_ragtruth_thr"]["f1"])

    def test_nli_and_judge_blocks_unchanged(self):
        b = self.out["medhallu"]
        assert b["nli"]["threshold"] == 0.3
        assert "n_distinct_scores" in b["judge"]

    def test_ragtruth_tasks_are_strata(self):
        assert self.out["ragtruth_qa"]["n"] == 5 and self.out["ragtruth_summary"]["n"] == 5


class TestJudgeAsPreds:
    def test_score_becomes_prob(self):
        j = toy_judge(toy_subset())
        out = rj.judge_as_preds(j)
        assert [p["prob"] for p in out] == [r["score"] for r in j]
        assert [p["row_key"] for p in out] == [r["row_key"] for r in j]

    def test_parse_error_refused(self):
        j = toy_judge(toy_subset())
        j[3] = {**j[3], "status": "parse_error", "verdict": None, "score": None}
        with pytest.raises(ValueError, match="parse"):
            rj.judge_as_preds(j)


def _cell(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


class StubBoot:
    """Records each call; returns real points (so the point check can pass) with fixed intervals."""

    def __init__(self):
        self.calls = []

    def __call__(self, labels, groups, probs_ref, probs_other, metric_fns, n_boot, seed, alpha):
        self.calls.append({"n_ref": len(probs_ref), "n_other": len(probs_other), "ref": [p.copy() for p in probs_ref],
                           "other": [p.copy() for p in probs_other], "n_boot": n_boot, "seed": seed, "n": len(labels)})
        out = {}
        for m, fn in metric_fns.items():
            r = float(np.mean([fn(labels, p) for p in probs_ref]))
            o = float(np.mean([fn(labels, p) for p in probs_other]))
            out[m] = {"ref": _cell(r, r - 0.1, r + 0.1), "other": _cell(o, o - 0.1, o + 0.1),
                      "diff": _cell(o - r, o - r - 0.05, o - r + 0.05), "n_valid": n_boot}
        return out


class TestJudgeBootstrap:
    def setup_method(self):
        self.subset = toy_subset()
        self.judge = toy_judge(self.subset)
        self.trained = toy_trained(self.subset)
        self.stub = StubBoot()
        self.out = rj.judge_bootstrap(self.subset, self.judge, self.trained, self.stub, n_boot=7, boot_seed=3)

    def test_comparisons_sources_and_count(self):
        assert [c["name"] for c in rj.JUDGE_COMPARISONS] == ["Judge - G", "Judge - G+C"]
        assert list(self.out["sources"]) == list(BOOT_SOURCES)
        assert self.out["n_intervals"] == 16 == rj.N_JUDGE_INTERVALS
        for src in self.out["sources"].values():
            assert [c["name"] for c in src["comparisons"]] == ["Judge - G", "Judge - G+C"]

    def test_calls_per_seed_then_seed_averaged(self):
        # 4 sources x 2 comparisons x (3 per seed + 1 summary)
        assert len(self.stub.calls) == 32
        assert all(c["n_boot"] == 7 and c["seed"] == 3 for c in self.stub.calls)
        first = self.stub.calls[:4]                    # ragtruth, Judge - G
        assert [(c["n_ref"], c["n_other"]) for c in first] == [(1, 1)] * 3 + [(3, 1)]
        assert all(c["n"] == 10 for c in self.stub.calls)

    def test_ref_is_the_seed_and_other_is_the_judge(self):
        c = self.stub.calls[4 + 1]                     # ragtruth, Judge - G+C, seed 43
        want_ref = [p["prob"] for p in self.trained["gc"]["run_seed43_gc"]["preds"] if p["source"] == "ragtruth"]
        want_judge = [r["score"] for r in self.judge if r["source"] == "ragtruth"]
        assert c["ref"][0].tolist() == pytest.approx(want_ref)
        assert c["other"][0].tolist() == pytest.approx(want_judge)

    def test_every_cell_secondary(self):
        for src in self.out["sources"].values():
            for c in src["comparisons"]:
                assert c["summary"]["primary"] == {m: False for m in BOOT_METRICS}
                assert c["other"] == "Judge"

    def test_primary_cells_untouched(self):
        assert PRIMARY == {("G+C - G", "ragbench_pubmedqa", "roc_auc"), ("G+C - G", "ragtruth", "roc_auc"),
                           ("NLI - G", "ragbench_pubmedqa", "roc_auc"), ("NLI - G", "ragtruth", "roc_auc")}
        assert not any(name.startswith("Judge") for name, _, _ in PRIMARY)

    def test_per_seed_summary(self):
        c = self.out["sources"]["medhallu"]["comparisons"][0]
        assert [x["seed"] for x in c["per_seed"]] == list(SEEDS)
        assert c["summary"]["descriptive"]["roc_auc"]["n_seeds"] == 3

    def test_source_info(self):
        s = self.out["sources"]["ragbench_covidqa"]
        assert (s["n"], s["n_pos"], s["n_groups"]) == (10, 5, 5)

    def test_rows_differ_raises(self):
        t = toy_trained(self.subset)
        t["gc"]["run_seed44_gc"]["preds"] = t["gc"]["run_seed44_gc"]["preds"][:-1]
        with pytest.raises(ValueError):
            rj.judge_bootstrap(self.subset, self.judge, t, StubBoot(), n_boot=1, boot_seed=0)

    def test_needs_seeds_42_43_44(self):
        t = toy_trained(self.subset)
        del t["g"]["run_seed44_g"]
        with pytest.raises(ValueError, match="seed"):
            rj.judge_bootstrap(self.subset, self.judge, t, StubBoot(), n_boot=1, boot_seed=0)


class TestBootPointCheck:
    def setup_method(self):
        self.subset = toy_subset()
        self.judge = toy_judge(self.subset)
        self.trained = toy_trained(self.subset)
        self.strata = rj.compare_methods(self.subset, self.judge, toy_preds(self.subset, 99), 0.3, self.trained)
        self.boot = rj.judge_bootstrap(self.subset, self.judge, self.trained, StubBoot(), n_boot=1, boot_seed=0)

    def test_points_match_the_table(self):
        rj.check_boot_points(self.boot, self.strata)

    def test_mismatch_raises(self):
        self.strata["medhallu"]["judge"]["roc_auc"] += 0.01
        with pytest.raises(ValueError, match="medhallu"):
            rj.check_boot_points(self.boot, self.strata)


class TestFormatWithCAndGC:
    def setup_method(self):
        subset = toy_subset()
        judge, trained = toy_judge(subset), toy_trained(subset)
        strata = rj.compare_methods(subset, judge, toy_preds(subset, 99), 0.3, trained)
        self.m = {
            "judge_header": {"model": "m", "digest": "d" * 64, "ollama_version": "0", "prompt_sha1": "p" * 40,
                             "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 64}},
            "n_rows": len(subset), "nli_model": "nli", "strata": strata,
            "runs": {k: {r: {"seed": v["seed"], "threshold": v["threshold"]} for r, v in d.items()}
                     for k, d in trained.items()},
            "bootstrap": rj.judge_bootstrap(subset, judge, trained, StubBoot(), n_boot=2000, boot_seed=0),
            "sanity": {"our_prompt": None, "paper_prompt": None, "paper_reference_f1": None,
                       "paper_reference_source": None, "bootstrap": "x"},
            "determinism": None,
            "latency": {"summary": {"pooled": {"median_s": 1, "p95_s": 2, "throughput_rps": 1, "n": 1},
                                    "per_source": {}, "per_task": {}},
                        "cold_threshold_s": 1.0, "n_cold": 0, "median_prompt_tokens": 1, "median_output_tokens": 1},
            "cost": None, "hardware": "hw", "git_sha": "abc", "git_dirty": False}
        self.text = rj.format_report(self.m)

    def test_c_and_gc_columns(self):
        for metric in ("AUROC", "PR-AUC", "F1"):
            assert f"{metric} C" in self.text and f"{metric} G+C" in self.text

    def test_threshold_sources_stated(self):
        assert rj.THRESHOLD_NOTE in self.text
        for phrase in ("G and NLI: tuned on RAGTruth validation",
                       "C and G+C: tuned on pooled PubMedQA + CovidQA clean validation",
                       "judge: its verdict"):
            assert phrase in rj.THRESHOLD_NOTE

    def test_bootstrap_section_is_secondary(self):
        assert "## Paired bootstrap: judge vs G and G+C (secondary)" in self.text
        assert "16 intervals" in self.text
        assert "no multiplicity correction" in self.text
        assert "not among the pre-specified primary cells" in self.text
        assert "B = 2000" in self.text and "RNG seed 0" in self.text
        assert "**primary**" not in self.text
