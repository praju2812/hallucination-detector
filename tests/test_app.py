"""Demo app (app/app.py): Clinical RAG Hallucination Checker, serving G+C only.

score() and explain_nli() are replaced by fakes, so no checkpoint or NLI model is needed.
Skipped when gradio is not installed (it is only in requirements-app.txt, not the training requirements).

Run: python -m pytest tests/test_app.py
"""

import json
import re

import pytest

gr = pytest.importorskip("gradio")

import app.app as appmod                      # noqa: E402
from src.nli import MODEL_ID as NLI_MODEL_ID  # noqa: E402

THR = 0.10
TUNED_ON = ["ragbench_pubmedqa", "ragbench_covidqa"]

# The /score schema before the rebuild (captured from the Phase 7 app): names, defaults, types, components.
OLD_PARAMS = [("question", False, None, "str", "Textbox"), ("context", False, None, "str", "Textbox"),
              ("response", False, None, "str", "Textbox"), ("use_nli", True, False, "bool", "Checkbox")]
OLD_RETURNS = [("float", "Number"), ("str", "Textbox"), ("str | float | bool | list | dict", "Json")]


# ---- fakes ----------------------------------------------------------------------------------------

class WordTok:
    """One token per whitespace word; pair adds 3 special tokens."""

    def __call__(self, text, add_special_tokens=True):
        ids = list(range(len(text.split())))
        return {"input_ids": ids}

    def num_special_tokens_to_add(self, pair=False):
        return 3 if pair else 2


class FakeCollator:
    tokenizer = WordTok()
    max_length = 1024


class FakeDetector:
    model_id = "run_seed44_x@525c33c"
    threshold = THR
    collator = FakeCollator()
    device = "cpu"
    snapshot = {"experiment": "G+C", "seed": 44, "git_sha": "525c33c", "input_format": "Question: {query} Context: {context}",
                "truncation": "fit_first",
                "config": {"model": {"name": "answerdotai/ModernBERT-base", "max_length": 1024, "resp_max": 384,
                                     "truncation": "fit_first"},
                           "data": {"train_path": ["data/unified_v2/train.jsonl", "data/clinical/train.jsonl.gz"]},
                           "train": {"select_sources": TUNED_ON}}}


def fake_score_at(prob):
    def f(q, c, r, det, nli=None):
        out = {"prob": prob, "label": int(prob >= det.threshold), "threshold": det.threshold, "model_id": det.model_id}
        if nli is not None:
            out["nli"] = {"prob": 0.6, "label": 1, "threshold": 0.3, "model_id": "nli", "n_pairs": 4}
        return out
    return f


fake_score = fake_score_at(0.8)


def fake_explain(q, c, r, nli):
    sents = [s.strip() + "." for s in r.split(".") if s.strip()]
    supports = [0.9 - 0.3 * i for i in range(len(sents))]
    w = min(range(len(supports)), key=supports.__getitem__)
    return {"prob": 1 - supports[w], "label": int(1 - supports[w] >= 0.3), "threshold": 0.3, "model_id": "nli@x",
            "n_pairs": len(sents), "sentences": [{"text": t, "support": s} for t, s in zip(sents, supports)],
            "weakest_index": w}


RESULTS = {"run": "run_seed44_x", "experiment": "G+C", "seed": 44,
           "test": {"ragbench_pubmedqa": {"pr_auc": 0.5392, "roc_auc": 0.7457, "f1": 0.5404, "prevalence": 0.2835,
                                          "n": 522, "n_pos": 148},
                    "ragbench_covidqa": {"pr_auc": 0.3166, "roc_auc": 0.5506, "f1": 0.2353, "prevalence": 0.1905,
                                         "n": 105, "n_pos": 20},
                    "medhallu": {"pr_auc": 0.9919, "roc_auc": 0.9903, "f1": 0.9569, "prevalence": 0.5,
                                 "n": 1998, "n_pos": 999}},
           "general": {"ragtruth": {"pr_auc": 0.5071, "roc_auc": 0.7869, "f1": 0.4588, "prevalence": 0.2022,
                                    "n": 1800, "n_pos": 364}}}


@pytest.fixture
def info(tmp_path):
    run = tmp_path / "run_seed44_x"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"threshold": THR, "threshold_tuned_on": TUNED_ON}))
    (run / "val_history.json").write_text(json.dumps([{"epoch": 0, "pr_auc": 0.48}, {"epoch": 1, "pr_auc": 0.5159}]))
    res = tmp_path / "res.json"
    res.write_text(json.dumps(RESULTS))
    return appmod.read_run_info(str(run), str(res))


@pytest.fixture
def examples():
    return appmod.load_examples()


def build(info, get_nli=None, score_fn=fake_score, examples=None):
    return appmod.build_demo(FakeDetector(), info, get_nli, score_fn=score_fn, explain_fn=fake_explain,
                             examples=examples)


# ---- unchanged plumbing ---------------------------------------------------------------------------

def test_predict_outputs_prob_label_details():
    predict = appmod.make_predict(FakeDetector(), get_nli=None, score_fn=fake_score)
    prob, label, details = predict("q", "ctx", "resp", False)
    assert prob == pytest.approx(0.8)
    assert label == appmod.LABEL_TEXT[1] == "hallucinated (unsupported by the context)"
    assert appmod.LABEL_TEXT[0] == "faithful (supported by the context)"
    assert details["threshold"] == THR and details["model_id"] == FakeDetector.model_id
    assert "nli" not in details


def test_predict_with_nli_only_when_ticked():
    loads = []

    def get_nli():
        loads.append(1)
        return "NLI"

    predict = appmod.make_predict(FakeDetector(), get_nli=get_nli, score_fn=fake_score)
    _, _, d0 = predict("q", "ctx", "resp", False)
    assert "nli" not in d0 and loads == []
    _, _, d1 = predict("q", "ctx", "resp", True)
    assert d1["nli"]["n_pairs"] == 4 and loads == [1]


def test_nli_loader_caches():
    calls = []
    get = appmod.cached_loader(lambda: calls.append(1) or "NLI")
    assert get() == "NLI" and get() == "NLI" and len(calls) == 1


def test_predict_nli_requested_but_disabled():
    predict = appmod.make_predict(FakeDetector(), get_nli=None, score_fn=fake_score)
    with pytest.raises(gr.Error):
        predict("q", "ctx", "resp", True)


def test_predict_bad_input_is_a_gradio_error():
    def raising(*a, **k):
        raise ValueError("fit_first_lengths needs a non-empty context and response")

    predict = appmod.make_predict(FakeDetector(), get_nli=None, score_fn=raising)
    with pytest.raises(gr.Error):
        predict("q", "", "resp", False)


def test_resolve_model_source_precedence(monkeypatch):
    for k in ("HD_RUN_DIR", "HD_CHECKPOINT", "HD_HUB_REPO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HD_RUN_DIR", "env_run")
    monkeypatch.setenv("HD_CHECKPOINT", "env.pt")
    assert appmod.resolve_model_source(run_dir="cli_run", checkpoint=None, hub_repo=None) == \
        {"kind": "local", "run_dir": "cli_run", "checkpoint": "env.pt"}
    monkeypatch.delenv("HD_RUN_DIR")
    monkeypatch.delenv("HD_CHECKPOINT")
    assert appmod.resolve_model_source(None, None, None) == \
        {"kind": "local", "run_dir": appmod.APP_DEFAULT_RUN_DIR, "checkpoint": None}
    monkeypatch.setenv("HD_HUB_REPO", "someone/hd-gc")
    assert appmod.resolve_model_source(None, None, None) == {"kind": "hub", "repo": "someone/hd-gc"}


# ---- G+C only -------------------------------------------------------------------------------------

def test_default_run_is_gc_seed44():
    assert appmod.APP_DEFAULT_RUN_DIR == "runs/run_seed44_20261126_011515"


@pytest.mark.parametrize("experiment", ["G", "C"])
def test_refuses_non_gc_runs(experiment):
    with pytest.raises(ValueError, match="G\\+C"):
        appmod.require_served_experiment({"experiment": experiment})
    appmod.require_served_experiment({"experiment": "G+C"})


# ---- app builds; /score API unchanged -------------------------------------------------------------

def test_demo_builds_with_one_public_endpoint(info, examples):
    demo = build(info, examples=examples)
    names = appmod.api_names(demo)
    assert "score" in names
    assert list(demo.get_api_info()["named_endpoints"]) == ["/score"]      # UI handlers are private


def test_score_api_signature_unchanged(info):
    ep = build(info).get_api_info()["named_endpoints"]["/score"]
    params = [(p["parameter_name"], p["parameter_has_default"], p["parameter_default"], p["python_type"]["type"],
               p["component"]) for p in ep["parameters"]]
    assert params == OLD_PARAMS
    assert [(r["python_type"]["type"], r["component"]) for r in ep["returns"]] == OLD_RETURNS


def test_score_api_over_http_returns_prob_label_details(info):
    from gradio_client import Client
    demo = build(info)
    demo.queue().launch(prevent_thread_lock=True, server_name="127.0.0.1", server_port=None, quiet=True)
    try:
        client = Client(demo.local_url, verbose=False)
        prob, label, details = client.predict("q", "ctx", "resp", False, api_name="/score")
    finally:
        demo.close()
    assert prob == pytest.approx(0.8)
    assert label == appmod.LABEL_TEXT[1]
    assert details == {"prob": 0.8, "label": 1, "threshold": THR, "model_id": FakeDetector.model_id}


# ---- run info and About (read from files, not typed) ----------------------------------------------

def test_read_run_info(info):
    assert info.threshold == THR and info.tuned_on == TUNED_ON
    assert info.val_pr_auc == pytest.approx(0.5159)
    assert info.results["seed"] == 44


def test_read_run_info_rejects_results_of_another_run(tmp_path, info):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(RESULTS, seed=43)))
    with pytest.raises(ValueError, match="seed"):
        appmod.read_run_info(str(tmp_path / "run_seed44_x"), str(bad), snapshot=FakeDetector.snapshot)


def test_about_reads_numbers_from_results_file(info):
    md = appmod.about_markdown(FakeDetector(), info)
    for v in ["0.539", "0.317", "0.992", "0.787", "0.28", "0.19", "105", "20"]:
        assert v in md, v
    for name in ["PubMedQA", "CovidQA", "MedHallu", "RAGTruth"]:
        assert name in md
    assert "this checkpoint (G+C, seed 44, single run)" in md
    assert "Reported results are mean ± SD over 3 seeds: see results/rq2.md." in md
    assert "0.10" in md and "0.5159" in md
    assert "same generation pipeline" in md and "abstract conclusions" in md and "LLM-annotated" in md
    assert "length artefact" not in md


def test_about_main_view_is_plain_language(info):
    md = appmod.about_markdown(FakeDetector(), info)
    main, tech = md.split("<details>", 1)
    assert ("Trained on RAGTruth and HaluEval (general) plus PubMedQA, CovidQA and MedHallu (clinical)") in main
    for jargon in ["data/", ".json", "525c33c", "results/rq2/run", "`"]:
        assert jargon not in main, jargon
    assert "Technical details" in tech
    for detail in ["data/unified_v2/train.jsonl", "data/clinical/train.jsonl.gz", "525c33c", "res.json",
                   "answerdotai/ModernBERT-base"]:
        assert detail in tech, detail


def test_training_sentence_from_snapshot_paths():
    assert appmod.training_sentence(["data/clinical/train.jsonl.gz"]) == \
        "Trained on PubMedQA, CovidQA and MedHallu (clinical)"
    with pytest.raises(ValueError):
        appmod.training_sentence(["data/other/train.jsonl"])


def test_about_and_whats_next_accordions_start_closed(info):
    cfg = build(info).config
    acc = {c["props"].get("label"): c["props"].get("open") for c in cfg["components"] if c.get("type") == "accordion"}
    assert acc == {"About this model": False, "What's next (planned, not built)": False}


def test_whats_next_items_are_future_work_without_dates():
    md = appmod.whats_next_markdown()
    for k in ["Span-level highlighting", "splitting long contexts", "Calibrated probabilities", "RAG pipeline",
              "CSV file", "clinical notes"]:
        assert k in md, k
    assert "not built" in md
    assert not re.search(r"\b20\d\d\b|\bwill\b|\bsoon\b", md, re.I)


def test_examples_come_before_the_input_fields_in_a_2x2_grid(info, examples):
    cfg = build(info, examples=examples).config
    comps = cfg["components"]
    order = [c["props"].get("label") or c["props"].get("value") for c in comps]
    first_ex = next(i for i, c in enumerate(comps) if c.get("type") == "button"
                    and re.match(r"^\d · ", str(c["props"].get("value"))))
    question = next(i for i, c in enumerate(comps) if c["props"].get("label") == "Question"
                    and c["props"].get("visible") is not False)
    assert first_ex < question, order
    ex = [c for c in comps if c.get("type") == "button" and re.match(r"^\d · ", str(c["props"].get("value")))]
    assert len(ex) == 4 and all(c["props"].get("variant") == "secondary" for c in ex)
    assert all(c["props"].get("size") in (None, "md", "lg") for c in ex)


# ---- result column wording ------------------------------------------------------------------------

BANNED = re.compile(r"probab|chance|supported by the context", re.I)


@pytest.mark.parametrize("prob,flagged", [(0.03, False), (0.0999, False), (0.10, True), (0.5, True)])
def test_verdict_follows_threshold(prob, flagged):
    html = appmod.verdict_html(prob, THR)
    if flagged:
        assert "Flagged: likely hallucinated" in html and "Not flagged" not in html
    else:
        assert "Not flagged" in html and "Flagged: likely" not in html
    assert 'aria-hidden="true"' in html                    # icon next to text, not colour alone
    assert not BANNED.search(html)


def test_score_bar_and_sentence(info):
    bar = appmod.score_bar_html(0.42, THR)
    assert "Hallucination score" in bar and "0.42" in bar and "0.10" in bar
    s = appmod.score_sentence(0.42, info)
    assert s == ("Hallucination score 0.42. Responses scoring 0.10 or above are flagged "
                 "(threshold tuned on pooled PubMedQA + CovidQA validation data).")
    assert not BANNED.search(bar) and not BANNED.search(s)


def test_score_sentence_reads_threshold_and_sources(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"threshold": 0.35, "threshold_tuned_on": ["ragtruth"]}))
    inf = appmod.read_run_info(str(run), None)
    assert "0.35 or above" in appmod.score_sentence(0.5, inf) and "RAGTruth validation" in appmod.score_sentence(0.5, inf)


def test_check_result_column(info):
    check = appmod.make_check(FakeDetector(), info, get_nli=None, score_fn=fake_score_at(0.04),
                              explain_fn=fake_explain)
    out = check("q", "ctx words", "resp words", False)
    assert "Not flagged" in out["verdict"]
    assert re.search(r"Checked in \d+ ms", out["timing"])
    assert out["trim_note"] == ""
    for k in ("verdict", "bar", "sentence", "timing"):
        assert not BANNED.search(out[k]), k
    assert ("The threshold is set low to catch more hallucinations, so some faithful answers are flagged too."
            in out["verdict"])


# ---- input checks ---------------------------------------------------------------------------------

@pytest.mark.parametrize("q,c,r,field", [("", "ctx", "resp", "question"), ("q", "  ", "resp", "context"),
                                          ("q", "ctx", "", "response")])
def test_empty_fields_are_friendly_errors(info, q, c, r, field):
    check = appmod.make_check(FakeDetector(), info, None, score_fn=fake_score, explain_fn=fake_explain)
    with pytest.raises(gr.Error, match=field):
        check(q, c, r, False)


def test_token_count_and_trim_note(info):
    col = FakeCollator()
    n = appmod.input_token_count(col, "q", "c " * 10, "r r")
    # "Question: q Context: c c ... c" = 3 + 10 words, response 2 words, 3 specials
    assert n == 13 + 2 + 3
    check = appmod.make_check(FakeDetector(), info, None, score_fn=fake_score, explain_fn=fake_explain)
    assert check("q", "c " * 10, "r r", False)["trim_note"] == ""
    long = check("q", "c " * 2000, "r r", False)["trim_note"]
    assert "2,008" in long and "1,024" in long


# ---- sentence-level explanation -------------------------------------------------------------------

def test_explanation_one_row_per_sentence_and_weakest(info):
    calls = []
    check = appmod.make_check(FakeDetector(), info, get_nli=lambda: calls.append(1) or "NLI",
                              score_fn=fake_score, explain_fn=fake_explain)
    out = check("q", "ctx", "First claim. Second claim. Third claim.", True)
    rows = out["sentences"]
    assert len(rows) == 3 and [r[3] for r in rows] == ["First claim.", "Second claim.", "Third claim."]
    assert [("weakest" in r[2]) for r in rows] == [False, False, True]
    assert "a separate sentence-checking model (NLI)" in out["nli_note"]
    assert NLI_MODEL_ID not in out["nli_note"]
    assert calls == [1]


def test_ui_handler_returns_one_table_row_per_sentence_with_weakest_highlighted(info, examples):
    check = appmod.make_check(FakeDetector(), info, get_nli=lambda: "NLI", score_fn=fake_score,
                              explain_fn=fake_explain)
    ui_check = appmod.make_ui_check(check, info, examples)
    out = ui_check("q", "ctx", "First claim. Second claim. Third claim.", True, None)
    assert len(out) == len(appmod.UI_OUTPUT_NAMES)
    table = dict(zip(appmod.UI_OUTPUT_NAMES, out))["table"]
    assert table["visible"] is True
    df = table["value"].data                                  # pandas Styler -> the rows shown
    assert list(df.columns) == appmod.SENTENCE_HEADERS
    assert df["Sentence"].tolist() == ["First claim.", "Second claim.", "Third claim."]
    assert all(0.0 <= v <= 1.0 for v in df["Support (0-1)"])
    styled = table["value"].to_html()
    assert styled.count(appmod.WEAKEST_BG) >= 1               # the weakest row has a background colour
    assert df["Note"].tolist()[2].startswith("weakest")


def test_ui_handler_hides_table_when_box_unticked(info, examples):
    check = appmod.make_check(FakeDetector(), info, get_nli=lambda: "NLI", score_fn=fake_score,
                              explain_fn=fake_explain)
    out = dict(zip(appmod.UI_OUTPUT_NAMES, appmod.make_ui_check(check, info, examples)("q", "c", "One.", False, None)))
    assert out["table"]["visible"] is False


def test_explanation_off_does_not_load_nli(info):
    calls = []
    check = appmod.make_check(FakeDetector(), info, get_nli=lambda: calls.append(1) or "NLI",
                              score_fn=fake_score, explain_fn=fake_explain)
    out = check("q", "ctx", "One. Two.", False)
    assert out["sentences"] == [] and calls == []


def test_explanation_requested_but_disabled(info):
    check = appmod.make_check(FakeDetector(), info, None, score_fn=fake_score, explain_fn=fake_explain)
    with pytest.raises(gr.Error):
        check("q", "ctx", "One.", True)


def test_nli_model_id_is_in_technical_details_only(info):
    assert NLI_MODEL_ID not in appmod.nli_note()
    main, tech = appmod.about_markdown(FakeDetector(), info).split("<details>", 1)
    assert NLI_MODEL_ID in tech and NLI_MODEL_ID not in main


def test_timing_has_no_device(info):
    check = appmod.make_check(FakeDetector(), info, None, score_fn=fake_score, explain_fn=fake_explain)
    t = check("q", "c", "r", False)["timing"]
    assert re.fullmatch(r"Checked in \d+ ms\.", t), t


# ---- examples -------------------------------------------------------------------------------------

def test_examples_file_has_four_pubmedqa_rows(examples):
    assert len(examples) == 4
    assert [e["rule"] for e in examples] == [1, 2, 3, 4]
    assert all(e["source"] == "ragbench_pubmedqa" for e in examples)
    assert examples[0]["label"] == 0 and examples[1]["label"] == 1 and examples[3]["label"] == 1
    assert examples[3]["prob"] < THR                          # the model miss
    assert len({e["row_key"] for e in examples}) == 4


def test_example_button_labels(examples):
    labels = [appmod.example_label(i, e, THR) for i, e in enumerate(examples)]
    assert labels == ["1 · Faithful answer, correctly cleared", "2 · Hallucinated answer, correctly flagged",
                      "3 · Faithful answer, flagged by mistake", "4 · Hallucinated answer, missed"]


@pytest.mark.parametrize("label,prob,kind", [(0, 0.05, "Faithful answer, correctly cleared"),
                                             (1, 0.5, "Hallucinated answer, correctly flagged"),
                                             (0, 0.10, "Faithful answer, flagged by mistake"),
                                             (1, 0.09, "Hallucinated answer, missed")])
def test_example_kind_from_label_and_saved_score(label, prob, kind):
    assert appmod.example_label(0, {"label": label, "prob": prob}, THR) == f"1 · {kind}"


@pytest.mark.parametrize("label,prob,line", [
    (1, 0.5, "RAGBench label: hallucinated. The checker agrees."),
    (1, 0.05, "RAGBench label: hallucinated. The checker disagrees."),
    (0, 0.05, "RAGBench label: faithful. The checker agrees."),
    (0, 0.5, "RAGBench label: faithful. The checker disagrees.")])
def test_example_line(label, prob, line):
    assert appmod.example_line(label, prob, THR) == line


def test_example_line_only_for_loaded_examples(info, examples):
    check = appmod.make_check(FakeDetector(), info, None, score_fn=fake_score_at(0.5), explain_fn=fake_explain)
    ui_check = appmod.make_ui_check(check, info, examples)
    with_ex = dict(zip(appmod.UI_OUTPUT_NAMES, ui_check(*appmod.example_fields(examples, 1), False, 1)))
    assert with_ex["example_line"] == "RAGBench label: hallucinated. The checker agrees."
    without = dict(zip(appmod.UI_OUTPUT_NAMES, ui_check("q", "c", "r", False, None)))
    assert without["example_line"] == ""


def test_editing_an_input_forgets_the_example(info, examples):
    q, c, r = appmod.example_fields(examples, 2)
    assert appmod.forget_if_edited(examples, q, c, r, 2)[0] == 2            # loading the example keeps it
    assert appmod.forget_if_edited(examples, q + " edited", c, r, 2) == (None, "")
    assert appmod.forget_if_edited(examples, q, c, r + "!", 2) == (None, "")
    assert appmod.forget_if_edited(examples, "q", "c", "r", None) == (None, "")
    cfg = build(info, examples=examples).config
    text_ids = {c["id"] for c in cfg["components"] if c.get("type") == "textbox" and c["props"].get("info")
                and c["props"].get("label") in ("Question", "Retrieved context", "Response")}
    assert len(text_ids) == 3                                 # the visible fields, not the hidden /score ones
    change_targets = {t[0] for d in cfg["dependencies"] for t in d["targets"] if t[1] == "change"}
    assert text_ids <= change_targets


def test_examples_load_and_score(info, examples):
    check = appmod.make_check(FakeDetector(), info, None, score_fn=fake_score, explain_fn=fake_explain)
    for i in range(len(examples)):
        q, c, r = appmod.example_fields(examples, i)
        assert (q, c, r) == (examples[i]["question"], examples[i]["context"], examples[i]["response"])
        assert "Flagged" in check(q, c, r, False)["verdict"]


# ---- API tab --------------------------------------------------------------------------------------

def test_api_tab_text(info):
    md = appmod.api_markdown(info)
    assert 'api_name="/score"' in md and "gradio_client" in md
    assert "hallucination score between 0 and 1" in md
    for k in ("question", "context", "response", "use_nli", "details"):
        assert k in md


def test_score_shown_with_three_decimals_near_threshold(info):
    assert appmod.fmt_score(0.42, THR) == "0.42"
    assert appmod.fmt_score(0.0999, THR) == "0.0999" and appmod.fmt_score(0.09996, THR) == "0.09996"
    assert appmod.fmt_score(0.0970, THR) == "0.097"                # 0.10 would read as flagged
    assert appmod.fmt_score(0.10000354, THR) == "0.10" and appmod.fmt_score(0.03, THR) == "0.03"
    assert "Not flagged" in appmod.verdict_html(0.0999, THR)
