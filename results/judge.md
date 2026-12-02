# RQ3: LLM judge vs G vs NLI (same rows)

Judge qwen2.5:14b (digest 7cdf5a0187d5c58cc5d, Ollama 0.33.1), temperature 0, seed 42, num_ctx 8192, num_predict 64, prompt sha1 34e2de183b. Score = signed confidence; F1 from the verdict. G = 3 seeds (mean ± SD), F1 at threshold (a); NLI = MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli, F1 at threshold (a). Rows: 405 (latency sample + clean CovidQA rows it lacks), natural prevalence. AUROC is the primary cross-method metric.

| stratum | prevalence (n_pos / n) | AUROC judge | AUROC G | AUROC NLI | PR-AUC judge | PR-AUC G | PR-AUC NLI | F1 judge | F1 G | F1 NLI | judge parse errors | judge distinct scores |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RAGTruth | 0.160 (16 / 100) | 0.776 | 0.820 ± 0.010 | 0.710 | 0.349 | 0.583 ± 0.026 | 0.416 | 0.473 | 0.457 ± 0.029 | 0.366 | 0 | 6 |
| RAGTruth QA | 0.180 (9 / 50) | 0.799 | 0.876 ± 0.031 | 0.642 | 0.379 | 0.750 ± 0.018 | 0.429 | 0.485 | 0.520 ± 0.019 | 0.364 | 0 | 6 |
| RAGTruth Summary | 0.140 (7 / 50) | 0.726 | 0.767 ± 0.081 | 0.774 | 0.326 | 0.382 ± 0.130 | 0.542 | 0.455 | 0.390 ± 0.093 | 0.370 | 0 | 5 |
| PubMedQA | 0.270 (27 / 100) | 0.732 | 0.622 ± 0.016 | 0.587 | 0.461 | 0.425 ± 0.021 | 0.304 | 0.582 | 0.440 ± 0.042 | 0.449 | 0 | 5 |
| CovidQA | 0.190 (20 / 105) | 0.781 | 0.583 ± 0.104 | 0.706 | 0.384 | 0.302 ± 0.109 | 0.301 | 0.516 | 0.305 ± 0.072 | 0.421 | 0 | 7 |
| MedHallu | 0.520 (52 / 100) | 0.928 | 0.584 ± 0.040 | 0.691 | 0.909 | 0.601 ± 0.038 | 0.675 | 0.887 | 0.587 ± 0.059 | 0.729 | 0 | 5 |

## MedHallu sanity check (same rows)

| prompt | F1 [95% CI] | paper reference |
|---|---|---|
| ours | 0.887 [0.821, 0.941] (n = 100/100) | |
| paper | not run | [CHECK]  |

CIs: 2000 cluster resamples by group_id, percentile 95% CI, seed 0.

## Determinism

20 rows scored twice: verdicts agree 20/20, identical raw output 20/20, max |score diff| 0, ranking changes 0 -> PASS.

## Judge latency (latency-sample rows, batch size 1)

Client wall time per request on Apple M2, 16.0 GB via Ollama (Metal): median 9.41 s, p95 13.39 s, throughput 0.104 req/s (n = 400). Requests with a model reload (load > 1.0 s): 0. Median prompt 698 tokens, output 21 tokens. G and NLI latencies were measured on the M2 CPU.

| stratum | n | median s | p95 s |
|---|---|---|---|
| ragtruth | 100 | 8.85 | 18.74 |
| ragbench_pubmedqa | 100 | 10.76 | 14.26 |
| ragbench_covidqa | 100 | 10.64 | 12.52 |
| medhallu | 100 | 8.00 | 10.25 |
| ragtruth_qa | 50 | 7.84 | 11.04 |
| ragtruth_summary | 50 | 9.39 | 19.72 |

## Notes

- Judge parse errors are excluded from the metrics; F1 with them counted as wrong is in metrics.json.
- Clinical rows are clean test rows; G and NLI predictions are taken from their existing files by row key.
- Report git c5cad2a (dirty=False).
