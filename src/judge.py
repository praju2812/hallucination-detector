"""Phase 8 (RQ3): LLM-as-judge (Qwen2.5-14B via Ollama, local on the M2).

The judge reads (query, context, response) and returns JSON {verdict, confidence 0-100}.
    score = confidence / 100 if verdict == "hallucinated" else 1 - confidence / 100   (decision, 25 Nov)
PR-AUC / AUROC come from the score, precision / recall / F1 from the verdict. Higher score = more likely
hallucinated, the same direction as G's prob and NLI's score.

Rows (decision, 25 Nov): results/latency/sample_seed42.jsonl (400 rows, natural prevalence) + the clean CovidQA
rows the sample does not hold (5), in the sample's sha1("<seed>:<row_key>") order.

CLI: scripts/score_judge.py (calls Ollama, resume-safe) and scripts/report_judge.py (metrics, latency, tables).
Spec: tests/test_judge.py.
"""

from __future__ import annotations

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

JUDGE_PROMPT: str | None = None   # Prajakta writes the final text (from DRAFT_A or DRAFT_B below)

# Draft A: short, definition-only. Same wording for every source; the response is judged ONLY against the context.
# + Few instructions to explain at the viva; closest to a plain zero-shot judge, like the NLI baseline.
# + Short prompt: lower prompt-eval time per call.
# - "Confidence" is left to the model's own sense; values may cluster (e.g. 90/95), giving ties in PR-AUC.
# - Does not say what to do with a refusal or "I don't know" answer, or with world knowledge that the context omits.
DRAFT_A = """You are checking whether a response is supported by the context it was generated from.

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

# Draft B: annotation-guideline style, closer to how RAGTruth was labelled (span-level unsupported content).
# + Explicit cases (contradiction, unsupported addition, numbers/names) and edge cases (refusals, paraphrase,
#   common-sense connective text), so behaviour is easier to predict and to discuss in error analysis.
# + Anchors the confidence scale, which may spread the scores (fewer ties).
# - Longer prompt (~150 more tokens per call) and more design choices to justify; the edge-case rules are
#   our choices, not taken from one dataset's guideline, and may suit RAGTruth better than MedHallu.
DRAFT_B = """You are an annotator checking a retrieval-augmented answer for hallucinations.

Context (the only allowed source of facts):
{context}

Question or instruction:
{query}

Response to check:
{answer}

Mark the response "hallucinated" if it contains at least one of:
1. a claim that contradicts the context;
2. a fact, number, name, date or causal claim that the context does not support (even if it is true in general);
3. a conclusion stated more strongly than the context allows.
Mark it "faithful" if every claim is supported by the context. Paraphrase, summarising and connecting phrases
are fine. A response that says the context does not contain the answer is faithful if that is true.

Give "confidence" from 0 to 100: 50 = a guess, 75 = fairly sure, 100 = certain.
Answer only in JSON: {"verdict": "hallucinated" or "faithful", "confidence": <0-100>}."""

# ---- MedHallu sanity pass (decision, 25 Nov) ------------------------------------------------------------
# The paper's exact prompt (setting with knowledge, no "not sure" option), rewritten only to use the placeholders
# above, and the paper's scoring protocol. Supplied by Prajakta; the paper pass refuses to run while None.
PAPER_PROMPT: str | None = None       # [CHECK] exact text from the MedHallu paper
PAPER_FORMAT: dict | None = None      # [CHECK] None = free text, as the paper's protocol expects (confirm)
PAPER_NUM_PREDICT: int = 64           # [CHECK] enough for the paper's expected answer
PAPER_F1_REF: float | None = None     # [CHECK] reported F1, Qwen2.5-14B, with knowledge
PAPER_F1_SOURCE: str | None = None    # [CHECK] table and setting the reference comes from


# ---- templates (Prajakta writes the bodies) ----------------------------------------------------------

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
    # TODO 1: row keys for the WHOLE clinical file (the same helper and the same input the sample used).
    # TODO 2: check every clinical sample key exists among them.
    # TODO 3: keep the CovidQA rows whose key is not in the sample.
    # TODO 4: order them the way the sample ordered rows within a stratum (look at how build_latency_sample sorts).
    # TODO 5: build the output dicts in the sample format.
    # CHECK: keys must be computed over the whole file, not over the CovidQA rows only. Does it matter here? Why?
    # CHECK: an empty sample must give every CovidQA row, in sha1 order.
    raise NotImplementedError


def build_prompt(row: dict, template: str) -> str:
    """The prompt text for one row.

    Inputs: row with "query", "context", "answer" (other fields ignored, the label above all);
            template with "{context}" and "{answer}", optionally "{query}".
    Output: the template with each placeholder replaced by the row's text, verbatim (no stripping).
    Raises ValueError if template is None, lacks {context} or {answer}, or has {query} while row["query"] is None.
    """
    # TODO 1: validate the template.
    # TODO 2: replace the placeholders with the row's text.
    # CHECK: context may contain "{" and "}" (str.format would break or substitute). Which call is safe?
    # CHECK: the answer text may itself contain "{query}". Replacing in which order avoids inserting into
    #        already-inserted text?
    raise NotImplementedError


def parse_judge_output(text: str | None) -> dict:
    """Parse the judge's raw response text. Never raises.

    Output: {"verdict": str | None, "confidence": int | None, "status": "ok" | "parse_error", "error": str | None}
        ok:          the text is a JSON object; verdict, stripped and lower-cased, is in VERDICTS; confidence is an
                     int (or an integral float such as 70.0, returned as int) in [0, 100]. Extra keys ignored.
        parse_error: anything else; verdict and confidence None, error = a short reason.
    """
    # TODO 1: handle None / empty text.
    # TODO 2: json.loads inside try/except; check the result is a dict.
    # TODO 3: validate verdict.
    # TODO 4: validate confidence.
    # CHECK: bool is a subclass of int in Python (True == 1). Should true be accepted?
    # CHECK: json.loads accepts NaN by default. Is NaN in [0, 100]?
    # CHECK: a response cut off by num_predict is invalid JSON; it must come back as parse_error, not raise.
    raise NotImplementedError


def judge_score(verdict: str, confidence: int) -> float:
    """Hallucination score in [0, 1] from the verdict and its confidence (signed confidence, decision 25 Nov).

    hallucinated -> confidence / 100; faithful -> 1 - confidence / 100. Returns a plain float.
    Raises ValueError if verdict is not in VERDICTS or confidence is None or outside [0, 100].
    """
    # TODO 1: validate.
    # TODO 2: return the signed score as a plain float.
    raise NotImplementedError


def parse_paper_output(text: str | None) -> dict:
    """Parse a response to PAPER_PROMPT with the MedHallu paper's scoring protocol. Never raises.

    Output: {"verdict": "hallucinated" | "faithful" | None, "status": "ok" | "parse_error", "error": str | None}
    [CHECK] Written once Prajakta supplies the paper's prompt and protocol (setting without "not sure").
    """
    # TODO 1: the protocol's rule for reading the answer (which tokens mean hallucinated / faithful).
    # TODO 2: anything the rule cannot read -> parse_error.
    # CHECK: case, surrounding whitespace, trailing punctuation, extra explanation after the answer.
    raise NotImplementedError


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
    # TODO 1: validate; split ok rows from parse errors.
    # TODO 2: counts and prevalence.
    # TODO 3: ranking metrics from the scores, guarded for one class.
    # TODO 4: verdict metrics: which existing helper gives P/R/F1 from 0/1 predictions (and what threshold then)?
    # TODO 5: errors-as-wrong: what predicted label is "wrong" for a positive row, and for a negative one?
    # CHECK: F1 must come from the verdict, not from score >= 0.5 (hallucinated with confidence 40 has score 0.4).
    raise NotImplementedError
