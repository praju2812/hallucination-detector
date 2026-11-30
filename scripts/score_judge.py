"""Phase 8 (RQ3): score the LLM judge with a local Ollama server. Resume-safe: re-run the same command.

Passes (each its own file under <out-root>/<model tag>/):
    main         every subset row (405), JUDGE_PROMPT, JSON schema output         predictions_main.jsonl
    paper        the subset's 100 MedHallu rows, PAPER_PROMPT (MedHallu sanity)   predictions_paper.jsonl
    determinism  20 subset rows (sha1 order) again with the main settings          predictions_determinism.jsonl

Usage (repo root; `ollama serve` running, `ollama pull qwen2.5:14b` done):
    python -m scripts.score_judge --pass main --limit 5 --out-root results/judge_smoke    # smoke, never reported
    python -m scripts.score_judge --pass main
    python -m scripts.score_judge --pass determinism
    python -m scripts.score_judge --pass paper

Subset: results/latency/sample_seed42.jsonl + clean CovidQA rows the sample lacks (src.judge.extra_covidqa_rows),
written once to <out-root>/<tag>/subset.jsonl and never rebuilt. Each predictions file starts with a header
(model digest, prompt sha1, options, schema, subset sha1, Ollama version); a restart skips finished rows and refuses
if any of those changed. One line per finished row, flushed and fsync'd; a line cut off by a kill is dropped.
Each start makes --warmup unrecorded calls first, so model loading is not inside a recorded request.
Parse errors are recorded (temperature 0: a retry would give the same text). HTTP errors stop the run unrecorded.

Spec: tests/test_judge_plumbing.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from scripts.measure_latency import _hash_order, sha1_file
from src.judge import (
    JUDGE_MODEL,
    JUDGE_SCHEMA,
    KEEP_ALIVE,
    OPTIONS,
    PAPER_NUM_PREDICT,
    build_prompt,
    extra_covidqa_rows,
    judge_score,
    parse_judge_output,
    parse_paper_output,
)
import src.judge as _judge
from src.rq1 import assign_row_keys
from utils.io import read_jsonl, write_jsonl

OUT_ROOT = "results/judge"
SAMPLE_PATH = "results/latency/sample_seed42.jsonl"
CLINICAL_TEST = "data/clinical/test.jsonl"
HOST = "http://localhost:11434"
PASSES = ("main", "paper", "determinism")
DETERMINISM_ROWS = 20
CHARS_PER_TOKEN = 3.0           # conservative estimate for the preflight length check (English ~4 chars/token)
HTTP_RETRIES = 3
# header fields that must not change between a run and its resume
HEADER_MATCH_KEYS = ("pass", "model", "digest", "prompt_sha1", "options", "format", "keep_alive", "subset_sha1",
                     "ollama_version")

def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def model_tag(model: str) -> str:
    return model.replace(":", "-").replace("/", "_")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- subset --------------------------------------------------------------------------------------------

def build_judge_subset(sample_rows: list[dict], clinical_rows: list[dict], seed: int) -> list[dict]:
    """Latency sample rows (as they are, in order) + the clean CovidQA rows the sample lacks."""
    extra = extra_covidqa_rows(clinical_rows, sample_rows, seed)
    rows = list(sample_rows) + list(extra)
    keys = [r["row_key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("judge subset has duplicate row keys")
    clin_keys = assign_row_keys(clinical_rows)
    cov = {k for k, r in zip(clin_keys, clinical_rows) if r["source"] == "ragbench_covidqa"}
    missing = cov - set(keys)
    if missing:
        raise ValueError(f"{len(missing)} clean CovidQA rows missing from the judge subset")
    return rows


def load_or_create_subset(path: str, sample_path: str, clinical_path: str, seed: int) -> tuple[list[dict], dict]:
    """Load the saved subset, or build and save it. Refuses if the sample or clinical file changed since."""
    sample_sha1, clinical_sha1 = sha1_file(sample_path), sha1_file(clinical_path)
    created = False
    if not os.path.exists(path):
        lines = read_jsonl(sample_path)
        if "_header" not in lines[0]:
            raise ValueError(f"{sample_path}: first line is not a sample header")
        rows = build_judge_subset(lines[1:], read_jsonl(clinical_path), seed)
        counts: dict = {}
        for r in rows:
            counts[r["source"]] = counts.get(r["source"], 0) + 1
        header = {"_header": {"seed": seed, "sample": sample_path, "sample_sha1": sample_sha1,
                              "clinical_test": clinical_path, "clinical_sha1": clinical_sha1,
                              "n_sample_rows": len(lines) - 1, "n_rows": len(rows), "per_source": counts,
                              "rule": "latency sample + clean CovidQA rows it lacks, sha1('<seed>:<row_key>') order",
                              "created_utc": now_utc()}}
        write_jsonl([header] + rows, path)
        created = True
    lines = read_jsonl(path)
    header, rows = lines[0].get("_header"), lines[1:]
    if header is None:
        raise ValueError(f"{path}: first line is not a subset header")
    for k, v in (("seed", seed), ("sample_sha1", sample_sha1), ("clinical_sha1", clinical_sha1)):
        if header[k] != v:
            raise ValueError(f"{path}: {k} is {header[k]!r} but now {v!r}; the subset is never rebuilt in place")
    return rows, {**header, "path": path, "sha1": sha1_file(path), "created": created}


def pass_rows(subset: list[dict], pass_name: str, seed: int, n_det: int = DETERMINISM_ROWS) -> list[dict]:
    if pass_name == "main":
        return list(subset)
    if pass_name == "paper":
        return [r for r in subset if r["source"] == "medhallu"]
    if pass_name == "determinism":
        return sorted(subset, key=lambda r: _hash_order(seed, r["row_key"]))[:n_det]
    raise ValueError(f"unknown pass {pass_name!r}")


def pass_config(pass_name: str) -> dict:
    """Prompt, output format and options of one pass. Exits if the pass's prompt is not written yet."""
    if pass_name in ("main", "determinism"):
        prompt = _judge.JUDGE_PROMPT            # read at call time (tests patch it)
        if prompt is None:
            sys.exit("src/judge.py JUDGE_PROMPT is not set yet (choose and finalise DRAFT_A or DRAFT_B)")
        return {"prompt": prompt, "prompt_sha1": sha1_text(prompt), "format": JUDGE_SCHEMA, "options": dict(OPTIONS),
                "parser": "parse_judge_output"}
    if pass_name == "paper":
        prompt = _judge.PAPER_PROMPT
        if prompt is None:
            sys.exit("src/judge.py PAPER_PROMPT is not set yet [CHECK]: the paper's exact prompt is needed")
        return {"prompt": prompt, "prompt_sha1": sha1_text(prompt), "format": _judge.PAPER_FORMAT,
                "options": {**OPTIONS, "num_predict": PAPER_NUM_PREDICT}, "parser": "parse_paper_output"}
    raise ValueError(f"unknown pass {pass_name!r}")


def check_prompt_lengths(rows: list[dict], cfg: dict) -> dict:
    """Refuse (exit) if any prompt might not fit num_ctx - num_predict (estimate: chars / CHARS_PER_TOKEN)."""
    limit = cfg["options"]["num_ctx"] - cfg["options"]["num_predict"]
    lengths = [len(build_prompt(r, cfg["prompt"])) for r in rows]
    max_chars = max(lengths)
    est = int(max_chars / CHARS_PER_TOKEN)
    if est >= limit:
        sys.exit(f"longest prompt {max_chars} chars (~{est} tokens) may not fit num_ctx - num_predict = {limit}")
    return {"max_chars": max_chars, "max_est_tokens": est, "limit": limit, "chars_per_token": CHARS_PER_TOKEN}


# ---- resumable predictions file -------------------------------------------------------------------------

def append_record(f, rec: dict) -> None:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def open_predictions(path: str, header: dict) -> list[dict]:
    """Records already in `path` (creating it with `header` if absent). Refuses a changed header."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            append_record(f, {"_header": header})
        return []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    elif lines:                                             # no final newline: last write was cut off
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:
            print(f"{path}: dropping a truncated last line ({len(lines[-1])} chars)", file=sys.stderr)
            lines = lines[:-1]
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(l + "\n" for l in lines))
            f.flush()
            os.fsync(f.fileno())
    parsed = []
    for i, line in enumerate(lines):
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: line {i + 1} is not JSON ({e})") from e
    old = parsed[0].get("_header") if parsed else None
    if old is None:
        raise ValueError(f"{path}: first line is not a header")
    diff = [k for k in HEADER_MATCH_KEYS if old.get(k) != header.get(k)]
    if diff:
        raise ValueError(f"{path} was written with different {', '.join(diff)}: "
                         + "; ".join(f"{k}: {old.get(k)!r} -> {header.get(k)!r}" for k in diff)
                         + ". Use another --out-root or remove the file deliberately.")
    recs = parsed[1:]
    keys = [r["row_key"] for r in recs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate row keys")
    return recs


# ---- Ollama ------------------------------------------------------------------------------------------------

class OllamaClient:
    def __init__(self, host: str = HOST, timeout: float = 600, opener=urllib.request.urlopen):
        self.host, self.timeout, self._open = host.rstrip("/"), timeout, opener

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.host + path, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if payload is None else "POST")
        with self._open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def version(self) -> str:
        return self._request("/api/version")["version"]

    def model_info(self, model: str) -> dict:
        tags = self._request("/api/tags")["models"]
        match = [m for m in tags if m.get("name") == model or m.get("model") == model]
        if not match:
            sys.exit(f"model {model} not found in Ollama (ollama pull {model})")
        show = self._request("/api/show", {"model": model})
        return {"model": model, "digest": match[0]["digest"], "details": show.get("details"),
                "template": show.get("template"), "system": show.get("system"),
                "modelfile_parameters": show.get("parameters"),
                "architecture": (show.get("model_info") or {}).get("general.architecture")}

    def generate(self, model: str, prompt: str, options: dict, fmt, keep_alive) -> dict:
        payload = {"model": model, "prompt": prompt, "stream": False, "options": options, "keep_alive": keep_alive}
        if fmt is not None:
            payload["format"] = fmt
        return self._request("/api/generate", payload)


def _ns(resp: dict, key: str):
    v = resp.get(key)
    return None if v is None else v / 1e9


def make_record(row: dict, pass_name: str, cfg: dict, resp: dict, client_seconds: float, session: int,
                started: str) -> dict:
    text = resp.get("response")
    if cfg["parser"] == "parse_judge_output":
        parsed = parse_judge_output(text)
        score = judge_score(parsed["verdict"], parsed["confidence"]) if parsed["status"] == "ok" else None
    else:
        parsed = {"confidence": None, **parse_paper_output(text)}
        score = None
    limit = cfg["options"]["num_ctx"] - cfg["options"]["num_predict"]
    pec = resp.get("prompt_eval_count")
    return {"row_key": row["row_key"], "source": row["source"], "task": row.get("task"), "group_id": row["group_id"],
            "label": int(row["label"]), "pass": pass_name, "status": parsed["status"], "verdict": parsed["verdict"],
            "confidence": parsed.get("confidence"), "score": score, "raw_response": text, "error": parsed["error"],
            "client_seconds": client_seconds, "total_duration_s": _ns(resp, "total_duration"),
            "load_duration_s": _ns(resp, "load_duration"), "prompt_eval_duration_s": _ns(resp, "prompt_eval_duration"),
            "eval_duration_s": _ns(resp, "eval_duration"), "prompt_eval_count": pec,
            "eval_count": resp.get("eval_count"), "done_reason": resp.get("done_reason"),
            "truncated_input": pec is not None and pec >= limit,
            "output_truncated": resp.get("done_reason") == "length", "session": session, "started_utc": started}


def _generate(client, model, prompt, cfg):
    for attempt in range(HTTP_RETRIES):
        try:
            return client.generate(model, prompt, cfg["options"], cfg["format"], KEEP_ALIVE)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == HTTP_RETRIES - 1:
                raise
            print(f"  HTTP error ({e}); retry {attempt + 1}/{HTTP_RETRIES - 1} in 10 s", file=sys.stderr)
            time.sleep(10)


def score_rows(client, model: str, rows: list[dict], pass_name: str, cfg: dict, path: str, header: dict,
               warmup: int = 2, limit: int | None = None) -> int:
    """Score the rows not yet in `path`, one call at a time, appending one record per row. Returns rows scored now."""
    done = open_predictions(path, header)
    wanted = {r["row_key"] for r in rows}
    stray = [r["row_key"] for r in done if r["row_key"] not in wanted]
    if stray:
        raise ValueError(f"{path}: {len(stray)} recorded rows are not in this pass's rows (e.g. {stray[0]})")
    have = {r["row_key"] for r in done}
    todo = [r for r in rows if r["row_key"] not in have]
    if limit is not None:
        todo = todo[:max(0, limit - len(done))]
    if not todo:
        print(f"  {pass_name}: {len(done)}/{len(rows)} rows already scored; nothing to do")
        return 0
    session = max((r.get("session", -1) for r in done), default=-1) + 1
    for r in rows[:warmup]:                                      # unrecorded: loads the model, warms caches
        _generate(client, model, build_prompt(r, cfg["prompt"]), cfg)
    print(f"  {pass_name}: session {session}, {len(done)} done, scoring {len(todo)} of {len(rows)} rows", flush=True)
    t_start = time.perf_counter()
    with open(path, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo):
            prompt = build_prompt(row, cfg["prompt"])
            started = now_utc()
            t0 = time.perf_counter()
            resp = _generate(client, model, prompt, cfg)
            secs = time.perf_counter() - t0
            rec = make_record(row, pass_name, cfg, resp, secs, session, started)
            append_record(f, rec)
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                el = time.perf_counter() - t_start
                eta = el / (i + 1) * (len(todo) - i - 1)
                print(f"    {len(done) + i + 1}/{len(rows)}  {el / (i + 1):.1f} s/row  ETA {eta / 60:.0f} min  "
                      f"last: {rec['status']} {rec['verdict']} {rec['confidence']}", flush=True)
    return len(todo)


# ---- main ----------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pass", dest="pass_name", required=True, choices=PASSES)
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--sample", default=SAMPLE_PATH)
    ap.add_argument("--clinical-test", default=CLINICAL_TEST)
    ap.add_argument("--seed", type=int, default=42, help="sample seed (sha1 order)")
    ap.add_argument("--warmup", type=int, default=2, help="unrecorded calls at every start")
    ap.add_argument("--limit", type=int, default=None, help="stop once this many rows are recorded (smoke)")
    ap.add_argument("--timeout", type=float, default=600, help="seconds per HTTP request")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    from src.train import git_state

    args = parse_args(argv)
    git = git_state()
    out_dir = os.path.join(args.out_root, model_tag(args.model))
    subset, sub_info = load_or_create_subset(os.path.join(out_dir, "subset.jsonl"), args.sample,
                                             args.clinical_test, args.seed)
    print(f"subset {sub_info['path']} ({len(subset)} rows, {'created' if sub_info['created'] else 'reused'})")
    cfg = pass_config(args.pass_name)
    rows = pass_rows(subset, args.pass_name, args.seed)
    lengths = check_prompt_lengths(rows, cfg)
    client = OllamaClient(args.host, args.timeout)
    try:
        version = client.version()
    except urllib.error.URLError as e:
        sys.exit(f"cannot reach Ollama at {args.host} ({e}); start it with `ollama serve`")
    info = client.model_info(args.model)
    print(f"model {args.model} digest {info['digest'][:16]} ollama {version}  pass {args.pass_name}: {len(rows)} rows")
    header = {"pass": args.pass_name, "model": args.model, "digest": info["digest"], "prompt_sha1": cfg["prompt_sha1"],
              "options": cfg["options"], "format": cfg["format"], "keep_alive": KEEP_ALIVE,
              "subset_sha1": sub_info["sha1"], "ollama_version": version,
              "prompt": cfg["prompt"], "parser": cfg["parser"], "model_info": info, "n_rows": len(rows),
              "subset": {k: v for k, v in sub_info.items() if k != "created"}, "prompt_lengths": lengths,
              "limit": args.limit, "warmup": args.warmup, "created_utc": now_utc(), **git}
    path = os.path.join(out_dir, f"predictions_{args.pass_name}.jsonl")
    n = score_rows(client, args.model, rows, args.pass_name, cfg, path, header, args.warmup, args.limit)
    sessions_path = os.path.join(out_dir, "sessions.jsonl")
    with open(sessions_path, "a", encoding="utf-8") as f:            # every start, for provenance
        append_record(f, {"pass": args.pass_name, "rows_scored": n, "finished_utc": now_utc(), "limit": args.limit,
                          "ollama_version": version, "digest": info["digest"], **git,
                          "command": " ".join(["python", "-m", "scripts.score_judge"] + (argv or sys.argv[1:]))})
    recs = read_jsonl(path)[1:]
    print(f"wrote {path}: {len(recs)}/{len(rows)} rows, parse errors {sum(r['status'] != 'ok' for r in recs)}, "
          f"truncated inputs {sum(r['truncated_input'] for r in recs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
