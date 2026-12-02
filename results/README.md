# Results

Index of `results/`, grouped by research question. Scripts run from the repo root as modules
(`python -m scripts.<name>`).

Training run folders (`config_snapshot.json`, `metrics.json`, `predictions.jsonl`, `val_history.json`) live in
`runs/`, not here; they are written by `src/train.py`. Checkpoints are not in the repo.

`<G run>` below is one of the three fit_first G runs: `run_seed42_20261120_225509`, `run_seed43_20261121_000845`,
`run_seed44_20261121_012213`. `<run>` is any of the nine G, C and G+C run folders in `runs/`.
`<model>` is `DeBERTa-v3-large-mnli-fever-anli-ling-wanli`.

## 1. Data and input length

| File or folder | Contents | Produced by |
|---|---|---|
| `phase1_truncation.md` | Truncation at 1,024 tokens on the general data (`data/unified_v2`, query field included), per split and source. Written before the truncation mode was recorded in the header; the tables match a fit_first re-run. | Printed output of `scripts/report_truncation.py` |
| `truncation_clinical.md` | The same truncation table on the clinical data (`data/clinical`), including test_full. | Printed output of `scripts/report_truncation.py` |
| `truncation_flags_v2.jsonl` | One line per general row (31,592): `split`, `idx`, `source`, `group_id`, `ctx_truncated`. Joins `predictions.jsonl` on (`split`, `idx`). Identical when regenerated under fit_first. | `scripts/report_truncation.py --per-row` |
| `analysis_2026-12-02/input_lengths.jsonl.gz`, `input_lengths.md` | Untruncated encoded input length of every row (general train / val / test; clinical train / val / clean test / test_full), one line per row; the .md gives n, mean + 2 SD, p95 and % over 1,024 tokens per split and source, with provenance. | `scripts/analysis/input_lengths.py` |
| `analysis/encoder_change_count.md` | Rows whose encoding changed from the legacy rule to fit_first, per source and split (general and clinical). | `scripts/analysis/encoder_change_count.py` at commit 966bc8d (removed with the legacy mode) |

## 2. Analyses of G

| File or folder | Contents | Produced by |
|---|---|---|
| `analysis_2026-11-11.md`, `analysis_2026-11-11/` | Frozen, from before the encoder change. Input lengths (general and clinical), test-side overlap, Summary length cue, question cue. Later runs never write here. | `scripts/analysis/a_lengths.py`, `a_lengths_clinical.py`, `b_test_overlap.py`, `c_summary_length_cue.py`, `d_question_cue.py` |
| `analysis_2026-11-21_G-fit-first/` | Current. A3 and C4 (the parts that depend on G's predictions) re-run on the fit_first G, with printed output; its README lists the parts that are unchanged. | `scripts/analysis/a_lengths.py`, `scripts/analysis/c_summary_length_cue.py` |

## 3. G training

| File or folder | Contents | Produced by |
|---|---|---|
| `phase2_G.md` | G (fit_first), seeds 42 to 44: per-source test metrics as mean +/- std, with RAGTruth-validation thresholds. | `scripts/summarize_runs.py runs --out results/phase2_G.md`, run when `runs/` held only the G runs |
| `kaggle_logs/wall_times_G.json`, `wall_times_C.json`, `wall_times_GC.json` | Training wall time in seconds per seed on the Kaggle T4, for G, C and G+C. | Written by the Kaggle training notebooks (`notebooks/kaggle/train_*.ipynb`) during a run and copied here; no repo script writes them |

## 4. RQ1: G zero-shot on clinical data

| File or folder | Contents | Produced by |
|---|---|---|
| `rq1/<G run>/predictions.jsonl`, `rq1/<G run>/scoring.json` | G scores per seed on clinical val and test_full, with scoring provenance (truncation mode included). | `scripts/score_rq1.py --run-dir runs/<G run>` |
| `rq1/<G run>/metrics.json`, `rq1/<G run>.json` | Per-seed metrics on full and clean clinical test (full detail; summary). | `scripts/report_rq1.py` |
| `rq1_G.md` | RQ1 tables across seeds, at thresholds tuned on (a) RAGTruth validation and (b) clinical validation. | `scripts/report_rq1.py` |

## 5. RQ2: C and G+C

| File or folder | Contents | Produced by |
|---|---|---|
| `runs/run_seed42_20261124_184829`, `run_seed43_20261124_204658`, `run_seed44_20261124_224636` | C run folders, seeds 42 to 44 (24 Nov, commit 525c33c). In `runs/`, not here. | `src/train.py` on Kaggle |
| `runs/run_seed42_20261125_190129`, `run_seed43_20261125_220828`, `run_seed44_20261126_011515` | G+C run folders, seeds 42 to 44 (25 to 26 Nov, commit 525c33c). In `runs/`, not here. | `src/train.py` on Kaggle |
| `rq2/<run>/metrics.json`, `rq2/<run>.json` | Per-run metrics for all nine runs (G, C and G+C) on clean and full clinical test and on general test, with thresholds and what they were tuned on, and the training data (full detail; summary). | `scripts/report_rq2.py` |
| `rq2.md` | G, C and G+C tables: training data, runs, general test, clean and full clinical test, F1 at each threshold. | `scripts/report_rq2.py` |

## 6. RQ3: accuracy

| File or folder | Contents | Produced by |
|---|---|---|
| `nli/<model>/predictions.jsonl`, `nli/<model>/scoring.json` | Zero-shot NLI scores on RAGTruth val and test and clinical val and test_full, with model revision and scoring provenance. | `scripts/score_nli.py` |
| `nli/<model>/metrics.json`, `nli/<model>.json` | NLI metrics per source (full detail; summary). | `scripts/report_nli.py` |
| `nli_baseline.md` | NLI baseline tables. | `scripts/report_nli.py` |
| `judge/qwen2.5-14b/subset.jsonl` | The 405 judge rows (the 400-row latency sample plus 5 clean CovidQA rows it lacks), with a header recording how they were chosen. | `scripts/score_judge.py` (first run writes it; never rebuilt) |
| `judge/qwen2.5-14b/predictions_main.jsonl` | Judge (Qwen2.5-14B via Ollama) verdict, confidence, score, raw output and timings per row (405), after a header with model digest, prompt sha1 and options. | `scripts/score_judge.py --pass main` |
| `judge/qwen2.5-14b/predictions_determinism.jsonl` | 20 rows scored again with the main settings, to check the judge is deterministic. | `scripts/score_judge.py --pass determinism` |
| `judge/qwen2.5-14b/sessions.jsonl` | One line per finished pass (main, determinism): rows scored, Ollama version, model digest, git SHA, command. | `scripts/score_judge.py` |
| `judge.md`, `judge/qwen2.5-14b/metrics.json` | Judge against G, C, G+C and NLI on the same 405 rows per stratum (AUROC, PR-AUC, F1), the determinism check, judge latency and the secondary paired bootstrap Judge - G and Judge - G+C. | `scripts/report_judge.py` |

## 7. Paired comparisons (RQ2, RQ3)

| File or folder | Contents | Produced by |
|---|---|---|
| `paired_bootstrap.md`, `paired_bootstrap.json` | Paired cluster bootstrap (group_id, B = 2000, seed 0) of AUROC and PR-AUC differences NLI - G, NLI - G+C, C - G, G+C - G on clean clinical test and RAGTruth test: per seed, seed-averaged CI, mean +/- SD across seeds. Primary cells pre-specified (30 Nov). Reads existing predictions only. | `scripts/report_paired_bootstrap.py` |

## 8. RQ3: latency and cost

| File or folder | Contents | Produced by |
|---|---|---|
| `latency/sample_seed42.jsonl` | The fixed 400-row latency sample shared by every method: 50 RAGTruth QA, 50 RAGTruth Summary, 100 per clean clinical test source. | `scripts/measure_latency.py` (first run writes it; later runs reuse it) |
| `latency/g_m2-cpu.json`, `latency/g_m2-cpu_requests.jsonl` | G (seed 43 run) on an Apple M2 CPU: summary (median, p95, throughput, hardware, exact command) and one line per request. No price given, so no cost. | `scripts/measure_latency.py --method g --device cpu --tag m2-cpu` (command recorded in the JSON) |
| `latency/nli_m2-cpu.json`, `latency/nli_m2-cpu_requests.jsonl` | The NLI baseline on the Apple M2 CPU: summary and one line per request. No price given, so no cost. | `scripts/measure_latency.py --method nli --device cpu --tag m2-cpu` |
| `latency/g_t4.json`, `latency/g_t4_requests.jsonl`, `latency/nli_t4.json`, `latency/nli_t4_requests.jsonl` | G (seed 43 run) and the NLI baseline on a Kaggle T4: summary with cost per 1,000 requests (stated hourly price and its source) and one line per request. | `scripts/measure_latency.py` on Kaggle (`notebooks/kaggle/latency_t4.ipynb`; commands recorded in the JSONs) |
| `latency/judge_m2-metal.json` | Judge latency on the Apple M2 GPU (Metal, via Ollama), from the client timings of the 400 latency-sample rows in `predictions_main.jsonl`. Not priced. | `scripts/report_judge.py` |

## 9. Figures

| File or folder | Contents | Produced by |
|---|---|---|
| `figures/study_design.{pdf,png}` | Study design diagram: data, preparation (unified schema, clinical overlap rule), detectors (G, C, G+C; NLI and the judge) and the evaluation for RQ1 to RQ3. A schematic; its counts are checked against the committed files by `tests/test_study_design.py`. | `scripts/make_study_design.py` |
| `figures/rq1_transfer_auroc.{pdf,png}` | RQ1: G's AUROC on RAGTruth test and the three clean clinical test sources, mean +/- SD across seeds. | `scripts/make_figures.py` |
| `figures/rq2_adaptation.{pdf,png}` | RQ2: G, C, G+C per source (clean clinical test, RAGTruth test); AUROC panel and PR-AUC panel with prevalence marked. | `scripts/make_figures.py` |
| `figures/rq3_frontier.{pdf,png}` | RQ3: AUROC on the judge rows against per-source median latency (log x), clean PubMedQA and RAGTruth; G and NLI on T4 and M2 CPU, C and G+C at G's T4 latency, judge on M2 GPU; cost per 1,000 where priced. | `scripts/make_figures.py` |
| `figures/rq2_pointrange.{pdf,png}` | RQ2 as point ranges: per source and model the mean, +/- SD and each seed; AUROC (from 0.4, chance line) above PR-AUC (prevalence marked). | `scripts/make_figures.py` |
| `figures/paired_forest.{pdf,png}` | Paired-bootstrap AUROC differences with 95% CIs: the four primary cells (`paired_bootstrap.json`), then Judge - G+C per source on the 405 judge rows (`judge/qwen2.5-14b/metrics.json`). | `scripts/make_figures.py` |
| `figures/input_lengths.{pdf,png}` | Encoded input length of general and clinical train rows, with the 1,024 window, mean + 2 SD and p95 (`analysis_2026-12-02/input_lengths.jsonl.gz`). | `scripts/make_figures.py` |
| `figures/g_score_distributions.{pdf,png}` | G seed 43's predicted probabilities by label on RAGTruth test and each clean clinical test, with its RAGTruth-validation and clinical-validation thresholds (`rq1/<run>/metrics.json`). | `scripts/make_figures.py` |
| `figures/latency_box.{pdf,png}` | Per-request latency per method and hardware (`latency/*_requests.jsonl`, judge timings on the latency-sample rows); medians equal the latency JSON medians. | `scripts/make_figures.py` |
| `figures/manifest.json` | Input files with sha1, git SHA and dirty flag at generation, every plotted value. | `scripts/make_figures.py` |

PNGs are 300 dpi. Every value is read from the files above; `tests/test_make_figures.py` checks that the drawn values equal them.
