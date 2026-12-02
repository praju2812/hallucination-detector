"""Phase 8 (RQ3): LLM-as-judge (Qwen2.5-14B via Ollama, local on the M2).

The judge reads (query, context, response) and returns JSON {verdict, confidence 0-100}.
The score is calculated as follows:
    score = confidence / 100 if verdict == "hallucinated" else 1 - confidence / 100

    PR-AUC / AUROC come from the score, precision / recall / F1 from the verdict. Higher score = more likely
hallucinated, the same direction as G's prob and NLI's score.

Rows: results/latency/sample_seed42.jsonl (400 rows, natural prevalence) + the clean CovidQA
rows the sample does not hold (5), in the sample's sha1("<seed>:<row_key>") order.

CLI: scripts/score_judge.py (calls Ollama, resume-safe) and scripts/report_judge.py (metrics, latency, tables).
Spec: tests/test_judge.py.
"""

import json
import re

import numpy as np

from scripts.measure_latency import SAMPLE_FIELDS, _hash_order
from src.metrics import ranking_metrics, thresholded_metrics
from src.rq1 import assign_row_keys

# ---- settings (recorded in every predictions header) -----------------------------------------------

JUDGE_MODEL = "qwen2.5:14b"
VERDICTS = ("hallucinated", "faithful")
OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 8192,       # Ollama's default context silently truncates long prompts; longest input ~3.5k tokens
    "num_predict": 64,     # the JSON answer is ~15-20 tokens
}
KEEP_ALIVE = -1            # keep the model loaded between calls (no reload inside the timed requests)
JUDGE_SCHEMA = {           # Ollama structured output (the "format" field)
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
    },
    "required": ["verdict", "confidence"],
}

# ---- prompts ---------------------------------------------------------------------------------------
# Placeholders: {context} and {answer} required, {query} optional. Filled by build_prompt (plain text
# replacement, so braces inside the data are safe). The label never enters the prompt.

JUDGE_PROMPT= """You are checking whether a response is supported by the context it was generated from.

Context:
{context}

Question or instruction:
{query}

Response:
{answer}

A response is "hallucinated" if any part of it is not supported by the context: it contradicts the context, or
adds facts, numbers or claims the context does not contain. Otherwise it is "faithful". Judge only against the
context, not your own knowledge.

Answer in JSON with "verdict" ("hallucinated" or "faithful") and "confidence" (0-100, how sure you are of the
verdict)."""


# ---- MedHallu sanity pass ------------------------------------------------------------
# The paper's exact prompt (setting with knowledge, no "not sure" option), rewritten only to use the placeholders
# above, and the paper's scoring protocol.
PAPER_PROMPT: str | None = None       # None: the MedHallu paper-protocol pass was not run
PAPER_FORMAT: dict | None = None      # [CHECK] None = free text, as the paper's protocol expects (confirm)
PAPER_NUM_PREDICT: int = 64           # [CHECK] enough for the paper's expected answer
PAPER_F1_REF: float | None = None     # [CHECK] reported F1, Qwen2.5-14B, with knowledge
PAPER_F1_SOURCE: str | None = None    # [CHECK] table and setting the reference comes from


def extra_covidqa_rows(clinical_rows: list[dict], sample_rows: list[dict], seed: int) -> list[dict]:
    """Clean CovidQA rows that the latency sample does not hold, in the sample's sha1 order.

    Inputs:
        clinical_rows: every row of data/clinical/test.jsonl (clean test), in file order.
        sample_rows:   the latency sample rows (results/latency/sample_seed42.jsonl without its header line).
        seed:          the sample seed (42).
    Output:
        new dicts in the latency-sample format (exactly the fields of scripts.measure_latency.SAMPLE_FIELDS,
        split_file = "clinical_test"), one per CovidQA row (source == "ragbench_covidqa") whose row key is not in
        the sample, sorted by sha1("<seed>:<row_key>"), i.e. the rows the sample would have taken next.
        Real data: 5 rows. Neither input is modified.
    Raises ValueError if a sample row that came from the clinical file (split_file "clinical_test") has a row key
    that is not in clinical_rows (the sample was drawn from another file).
    """
    # get row keys for the clinical rows, and a dict by key for fast lookup.
    keys = assign_row_keys(clinical_rows)
    by_key = dict(zip(keys, clinical_rows))

    # Check that every sample row that came from the clinical file is in the clinical rows.
    for s in sample_rows:
        if s.get("split_file") == "clinical_test" and s["row_key"] not in by_key:
            raise ValueError(f"sample row {s['row_key']} is not in the clinical test file")

    # get the extra rows, sort by sha1("<seed>:<row_key>"), and return them in the sample's format.
    sample_keys = {s["row_key"] for s in sample_rows}
    extra = [k for k, r in by_key.items() if r["source"] == "ragbench_covidqa" and k not in sample_keys]
    extra.sort(key=lambda k: _hash_order(seed, k))

    return [{"row_key": k, "source": by_key[k]["source"], "task": by_key[k].get("task"),
             "group_id": by_key[k].get("group_id"), "query": by_key[k].get("query"),
             "context": by_key[k]["context"], "answer": by_key[k]["answer"],
             "label": by_key[k]["label"], "split_file": "clinical_test"} for k in extra]

def build_prompt(row: dict, template: str) -> str:
    """The prompt text for one row.

    Inputs: row with "query", "context", "answer" (other fields ignored, the label above all);
            template with "{context}" and "{answer}", optionally "{query}".
    Output: the template with each placeholder replaced by the row's text, verbatim (no stripping).
    Raises ValueError if template is None, lacks {context} or {answer}, or has {query} while row["query"] is None.
    """

    # validate the template and row, then replace the placeholders with the row's text.
    if template is None:
        raise ValueError("template is None")
    
    if "{context}" not in template or "{answer}" not in template:
        raise ValueError("template needs {context} and {answer}")
    
    if "{query}" in template and row.get("query") is None:
        raise ValueError("template uses {query} but the row has no query")
    
    values = {"context": row["context"], "answer": row["answer"], "query": row.get("query") or ""}

    return re.sub(r"\{(context|query|answer)\}", lambda m: values[m.group(1)], template)


def parse_judge_output(text: str | None) -> dict:
    """Parse the judge's raw response text. Never raises.

    Output: {"verdict": str | None, "confidence": int | None, "status": "ok" | "parse_error", "error": str | None}
        ok:          the text is a JSON object; verdict, stripped and lower-cased, is in VERDICTS; confidence is an
                     int (or an integral float such as 70.0, returned as int) in [0, 100]. Extra keys ignored.
        parse_error: anything else; verdict and confidence None, error = a short reason.
    """
    # handle None / empty text.
    if not text or not text.strip():
        return {"verdict": None, "confidence": None, "status": "parse_error", "error": "empty response"}
    
    # json.loads inside try/except; check the result is a dict.
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"verdict": None, "confidence": None, "status": "parse_error", "error": "invalid JSON"}
    if not isinstance(data, dict):
        return {"verdict": None, "confidence": None, "status": "parse_error", "error": "not a JSON object"}

    # validate verdict.
    v = data.get("verdict")

    if not isinstance(v, str) or v.strip().lower() not in VERDICTS:
        return {"verdict": None, "confidence": None, "status": "parse_error", "error": "missing or invalid verdict"}

    # validate confidence.
    c = data.get("confidence")
    if isinstance(c, bool) or not isinstance(c, (int, float)) or (isinstance(c, float) and not c.is_integer()):
        return {"verdict": None, "confidence": None, "status": "parse_error", "error": "missing or invalid confidence"}
    if not 0 <= c <= 100:
        return {"verdict": None, "confidence": None, "status": "parse_error", "error": "confidence out of range [0, 100]"}
    
    return {"verdict": v.strip().lower(), "confidence": int(c), "status": "ok", "error": None}

def judge_score(verdict: str, confidence: int) -> float:
    """Hallucination score in [0, 1] from the verdict and its confidence (signed confidence, so the verdict becomes a ranking score for AUROC and PR-AUC).

    hallucinated -> confidence / 100; faithful -> 1 - confidence / 100. Returns a plain float.
    Raises ValueError if verdict is not in VERDICTS or confidence is None or outside [0, 100].
    """
    if verdict not in VERDICTS:
        raise ValueError("verdict must be in VERDICTS")
    if confidence is None:
        raise ValueError("confidence cannot be None")
    if not 0 <= confidence <= 100:
        raise ValueError("confidence must be in [0, 100]")
    if verdict == "hallucinated":
        return confidence / 100
    else:
        return 1 - confidence / 100


def parse_paper_output(text: str | None) -> dict:
    """Parse a response to PAPER_PROMPT with the MedHallu paper's scoring protocol. Never raises.

    Output: {"verdict": "hallucinated" | "faithful" | None, "status": "ok" | "parse_error", "error": str | None}
    """
    # # the protocol's rule for reading the answer (which tokens mean hallucinated / faithful).
    # if not text or not text.strip():
    #     return {"verdict": None, "status": "parse_error", "error": "empty response"}
    
    # # anything the rule cannot read -> parse_error.
    # if text.strip().lower() == "hallucinated":
    #     return {"verdict": "hallucinated", "status": "ok", "error": None}
    # if text.strip().lower() == "faithful":
    #     return {"verdict": "faithful", "status": "ok", "error": None}
    # return {"verdict": None, "status": "parse_error", "error": "invalid response"}

    raise NotImplementedError("parse_paper_output is not implemented: the MedHallu paper-protocol pass was not run")

def judge_metrics(preds: list[dict]) -> dict:
    """Judge metrics for one subset of rows (one source, or one RAGTruth task).

    Input: judge prediction records, each with "label" (0/1), "status" ("ok" | "parse_error"),
           "verdict" and "score" (None unless status == "ok").
    Output (plain Python types):
        {"n", "n_pos", "prevalence",              # over ALL rows, parse errors included
         "n_ok", "n_parse_errors",
         "pr_auc", "roc_auc",                     # from score, ok rows only (src.metrics.ranking_metrics);
                                                  #   None if the ok rows have one class only (or none)
         "precision", "recall", "f1",             # from VERDICT (hallucinated = positive), ok rows only;
                                                  #   None if there are no ok rows
         "f1_errors_as_wrong",                    # F1 over ALL rows, each parse error counted as a wrong verdict
         "n_distinct_scores"}                     # distinct score values among ok rows (ties flatten PR-AUC)
    Raises ValueError if preds is empty or any label is not 0/1.
    """
    #  validate; split ok rows from parse errors.
    if not preds:
        raise ValueError("preds cannot be empty")
    
    for row in preds:
        if row.get("label") not in (0, 1):
            raise ValueError("label must be 0 or 1")
        if row.get("status") not in ("ok", "parse_error"):
            raise ValueError("status must be 'ok' or 'parse_error'")
        if row.get("verdict") not in ("hallucinated", "faithful", None):
            raise ValueError("verdict must be 'hallucinated', 'faithful', or None")
        if row.get("score") is not None and not isinstance(row.get("score"), (int, float)):
            raise ValueError("score must be a number or None")

    # counts and prevalence.
    cases = len(preds)
    n_pos = sum(row["label"] for row in preds)
    prevalence = n_pos / cases if cases > 0 else None

    ok = [r for r in preds if r["status"] == "ok"]
    n_ok = len(ok)
    n_parse_errors = cases - n_ok
    y_ok = np.array([r["label"] for r in ok], dtype=float)
    if ok and len(set(y_ok)) == 2:
        m = ranking_metrics(y_ok, np.array([r["score"] for r in ok], dtype=float))
        pr_auc, roc_auc = float(m["pr_auc"]), float(m["roc_auc"])
    else:
        pr_auc = roc_auc = None
    if ok:
        pred_ok = np.array([1.0 if r["verdict"] == "hallucinated" else 0.0 for r in ok])
        t = thresholded_metrics(y_ok, pred_ok, 0.5)
        precision, recall, f1 = float(t["precision"]), float(t["recall"]), float(t["f1"])
    else:
        precision = recall = f1 = None
    # errors as wrong: a parse error predicts the opposite of the true label
    y_all = np.array([r["label"] for r in preds], dtype=float)
    pred_all = np.array([(1.0 if r["verdict"] == "hallucinated" else 0.0) if r["status"] == "ok"
                         else 1.0 - r["label"] for r in preds])
    f1_errors_as_wrong = float(thresholded_metrics(y_all, pred_all, 0.5)["f1"])
    n_distinct_scores = len({r["score"] for r in ok}) if ok else None

    return {
        "n": cases,
        "n_pos": n_pos,
        "prevalence": prevalence,
        "n_ok": n_ok,
        "n_parse_errors": n_parse_errors,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_errors_as_wrong": f1_errors_as_wrong,
        "n_distinct_scores": n_distinct_scores,
    }

