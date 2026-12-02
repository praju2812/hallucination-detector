# RQ3: LLM judge vs G, C, G+C and NLI (same rows)

Judge qwen2.5:14b (digest 7cdf5a0187d5c58cc5d, Ollama 0.33.1), temperature 0, seed 42, num_ctx 8192, num_predict 64, prompt sha1 34e2de183b. Score = signed confidence; F1 from the verdict. Trained models: G 3, C 3, G+C 3 seeds (mean ± SD). NLI = MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli. Rows: 405 (latency sample + clean CovidQA rows it lacks), natural prevalence. AUROC is the primary cross-method metric.

Threshold sources: G and NLI: tuned on RAGTruth validation (threshold (a)); C and G+C: tuned on pooled PubMedQA + CovidQA clean validation (each run's own threshold); judge: its verdict (no threshold).

### AUROC

| stratum | prevalence (n_pos / n) | AUROC judge | AUROC G | AUROC C | AUROC G+C | AUROC NLI |
|---|---|---|---|---|---|---|
| RAGTruth | 0.160 (16 / 100) | 0.776 | 0.820 ± 0.010 | 0.426 ± 0.127 | 0.811 ± 0.021 | 0.710 |
| RAGTruth QA | 0.180 (9 / 50) | 0.799 | 0.876 ± 0.031 | 0.422 ± 0.081 | 0.842 ± 0.020 | 0.642 |
| RAGTruth Summary | 0.140 (7 / 50) | 0.726 | 0.767 ± 0.081 | 0.426 ± 0.251 | 0.792 ± 0.010 | 0.774 |
| PubMedQA | 0.270 (27 / 100) | 0.732 | 0.622 ± 0.016 | 0.700 ± 0.063 | 0.725 ± 0.021 | 0.587 |
| CovidQA | 0.190 (20 / 105) | 0.781 | 0.583 ± 0.104 | 0.556 ± 0.084 | 0.598 ± 0.051 | 0.706 |
| MedHallu | 0.520 (52 / 100) | 0.928 | 0.584 ± 0.040 | 0.982 ± 0.016 | 0.980 ± 0.008 | 0.691 |

### PR-AUC

| stratum | prevalence (n_pos / n) | PR-AUC judge | PR-AUC G | PR-AUC C | PR-AUC G+C | PR-AUC NLI |
|---|---|---|---|---|---|---|
| RAGTruth | 0.160 (16 / 100) | 0.349 | 0.583 ± 0.026 | 0.155 ± 0.037 | 0.444 ± 0.038 | 0.416 |
| RAGTruth QA | 0.180 (9 / 50) | 0.379 | 0.750 ± 0.018 | 0.164 ± 0.021 | 0.506 ± 0.076 | 0.429 |
| RAGTruth Summary | 0.140 (7 / 50) | 0.326 | 0.382 ± 0.130 | 0.213 ± 0.119 | 0.415 ± 0.029 | 0.542 |
| PubMedQA | 0.270 (27 / 100) | 0.461 | 0.425 ± 0.021 | 0.517 ± 0.065 | 0.546 ± 0.044 | 0.304 |
| CovidQA | 0.190 (20 / 105) | 0.384 | 0.302 ± 0.109 | 0.301 ± 0.087 | 0.341 ± 0.040 | 0.301 |
| MedHallu | 0.520 (52 / 100) | 0.909 | 0.601 ± 0.038 | 0.987 ± 0.009 | 0.986 ± 0.006 | 0.675 |

### F1

| stratum | prevalence (n_pos / n) | F1 judge | F1 G | F1 C | F1 G+C | F1 NLI |
|---|---|---|---|---|---|---|
| RAGTruth | 0.160 (16 / 100) | 0.473 | 0.457 ± 0.029 | 0.150 ± 0.118 | 0.417 ± 0.008 | 0.366 |
| RAGTruth QA | 0.180 (9 / 50) | 0.485 | 0.520 ± 0.019 | 0.167 ± 0.144 | 0.511 ± 0.046 | 0.364 |
| RAGTruth Summary | 0.140 (7 / 50) | 0.455 | 0.390 ± 0.093 | 0.132 ± 0.117 | 0.341 ± 0.022 | 0.370 |
| PubMedQA | 0.270 (27 / 100) | 0.582 | 0.440 ± 0.042 | 0.520 ± 0.055 | 0.500 ± 0.023 | 0.449 |
| CovidQA | 0.190 (20 / 105) | 0.516 | 0.305 ± 0.072 | 0.309 ± 0.101 | 0.309 ± 0.077 | 0.421 |
| MedHallu | 0.520 (52 / 100) | 0.887 | 0.587 ± 0.059 | 0.940 ± 0.023 | 0.948 ± 0.014 | 0.729 |

### Judge output

| stratum | parse errors | distinct scores |
|---|---|---|
| RAGTruth | 0 | 6 |
| RAGTruth QA | 0 | 6 |
| RAGTruth Summary | 0 | 5 |
| PubMedQA | 0 | 5 |
| CovidQA | 0 | 7 |
| MedHallu | 0 | 5 |

## Paired bootstrap: judge vs G and G+C (secondary)

Judge minus reference on the same rows (positive = judge higher). Percentile bootstrap over group_id clusters, B = 2000, RNG seed 0, as scripts/report_paired_bootstrap.py: one draw of groups per resample shared by both methods; resamples with one class only skipped (n_valid). The judge is deterministic, so per seed it is compared with each G or G+C seed; the seed-averaged CI reflects test-set sampling only. 16 intervals (2 comparisons x 4 sources x 2 metrics), no multiplicity correction. All are secondary: they are not among the pre-specified primary cells (results/paired_bootstrap.md), which are unchanged.

| source | n (pos / groups) | Comparison | Metric | Ref (mean of seeds) | Judge | Diff, seed-averaged [95% CI] | n_valid | Per-seed diff mean +/- SD | Per-seed CIs excluding 0 | Cell |
|---|---|---|---|---|---|---|---|---|---|---|
| RAGTruth | 100 (16 / 95) | Judge - G | AUROC | 0.8202 | 0.7760 | -0.0441 [-0.2085, +0.1250] | 2000 | -0.0441 +/- 0.0098 | 0 of 3 | secondary |
| RAGTruth | 100 (16 / 95) | Judge - G | PR-AUC | 0.5832 | 0.3489 | -0.2343 [-0.4598, +0.0291] | 2000 | -0.2343 +/- 0.0261 | 0 of 3 | secondary |
| RAGTruth | 100 (16 / 95) | Judge - G+C | AUROC | 0.8108 | 0.7760 | -0.0347 [-0.2028, +0.1262] | 2000 | -0.0347 +/- 0.0205 | 0 of 3 | secondary |
| RAGTruth | 100 (16 / 95) | Judge - G+C | PR-AUC | 0.4442 | 0.3489 | -0.0953 [-0.3383, +0.1218] | 2000 | -0.0953 +/- 0.0382 | 0 of 3 | secondary |
| PubMedQA | 100 (27 / 91) | Judge - G | AUROC | 0.6217 | 0.7319 | +0.1102 [-0.0314, +0.2598] | 2000 | +0.1102 +/- 0.0155 | 0 of 3 | secondary |
| PubMedQA | 100 (27 / 91) | Judge - G | PR-AUC | 0.4249 | 0.4611 | +0.0362 [-0.1497, +0.1902] | 2000 | +0.0362 +/- 0.0215 | 0 of 3 | secondary |
| PubMedQA | 100 (27 / 91) | Judge - G+C | AUROC | 0.7247 | 0.7319 | +0.0072 [-0.1096, +0.1265] | 2000 | +0.0072 +/- 0.0213 | 0 of 3 | secondary |
| PubMedQA | 100 (27 / 91) | Judge - G+C | PR-AUC | 0.5465 | 0.4611 | -0.0853 [-0.2585, +0.1032] | 2000 | -0.0853 +/- 0.0442 | 0 of 3 | secondary |
| CovidQA | 105 (20 / 105) | Judge - G | AUROC | 0.5827 | 0.7809 | +0.1981 [+0.0366, +0.3403] | 2000 | +0.1981 +/- 0.1038 | 1 of 3 | secondary |
| CovidQA | 105 (20 / 105) | Judge - G | PR-AUC | 0.3020 | 0.3839 | +0.0819 [-0.0990, +0.2615] | 2000 | +0.0819 +/- 0.1092 | 1 of 3 | secondary |
| CovidQA | 105 (20 / 105) | Judge - G+C | AUROC | 0.5982 | 0.7809 | +0.1826 [+0.0028, +0.3644] | 2000 | +0.1826 +/- 0.0505 | 1 of 3 | secondary |
| CovidQA | 105 (20 / 105) | Judge - G+C | PR-AUC | 0.3413 | 0.3839 | +0.0426 [-0.1588, +0.2503] | 2000 | +0.0426 +/- 0.0397 | 0 of 3 | secondary |
| MedHallu | 100 (52 / 98) | Judge - G | AUROC | 0.5841 | 0.9281 | +0.3440 [+0.2538, +0.4398] | 2000 | +0.3440 +/- 0.0403 | 3 of 3 | secondary |
| MedHallu | 100 (52 / 98) | Judge - G | PR-AUC | 0.6008 | 0.9095 | +0.3087 [+0.1921, +0.4047] | 2000 | +0.3087 +/- 0.0375 | 3 of 3 | secondary |
| MedHallu | 100 (52 / 98) | Judge - G+C | AUROC | 0.9804 | 0.9281 | -0.0523 [-0.1055, -0.0069] | 2000 | -0.0523 +/- 0.0080 | 2 of 3 | secondary |
| MedHallu | 100 (52 / 98) | Judge - G+C | PR-AUC | 0.9859 | 0.9095 | -0.0764 [-0.1426, -0.0296] | 2000 | -0.0764 +/- 0.0056 | 3 of 3 | secondary |

Per seed:

| source | Comparison | Seed | Metric | Ref | Judge | Diff [95% CI] | n_valid |
|---|---|---|---|---|---|---|---|
| RAGTruth | Judge - G | 42 | AUROC | 0.8095 | 0.7760 | -0.0335 [-0.1942, +0.1549] | 2000 |
| RAGTruth | Judge - G | 42 | PR-AUC | 0.5937 | 0.3489 | -0.2448 [-0.4885, +0.0313] | 2000 |
| RAGTruth | Judge - G | 43 | AUROC | 0.8222 | 0.7760 | -0.0461 [-0.2225, +0.1188] | 2000 |
| RAGTruth | Judge - G | 43 | PR-AUC | 0.5535 | 0.3489 | -0.2046 [-0.4519, +0.0656] | 2000 |
| RAGTruth | Judge - G | 44 | AUROC | 0.8289 | 0.7760 | -0.0528 [-0.2280, +0.1267] | 2000 |
| RAGTruth | Judge - G | 44 | PR-AUC | 0.6024 | 0.3489 | -0.2535 [-0.4879, +0.0241] | 2000 |
| RAGTruth | Judge - G+C | 42 | AUROC | 0.8125 | 0.7760 | -0.0365 [-0.2183, +0.1408] | 2000 |
| RAGTruth | Judge - G+C | 42 | PR-AUC | 0.4095 | 0.3489 | -0.0606 [-0.3275, +0.1634] | 2000 |
| RAGTruth | Judge - G+C | 43 | AUROC | 0.8304 | 0.7760 | -0.0543 [-0.2026, +0.0982] | 2000 |
| RAGTruth | Judge - G+C | 43 | PR-AUC | 0.4379 | 0.3489 | -0.0890 [-0.3539, +0.1235] | 2000 |
| RAGTruth | Judge - G+C | 44 | AUROC | 0.7894 | 0.7760 | -0.0134 [-0.1832, +0.1591] | 2000 |
| RAGTruth | Judge - G+C | 44 | PR-AUC | 0.4851 | 0.3489 | -0.1362 [-0.3751, +0.1192] | 2000 |
| PubMedQA | Judge - G | 42 | AUROC | 0.6068 | 0.7319 | +0.1251 [-0.0299, +0.2867] | 2000 |
| PubMedQA | Judge - G | 42 | PR-AUC | 0.4004 | 0.4611 | +0.0607 [-0.1656, +0.2189] | 2000 |
| PubMedQA | Judge - G | 43 | AUROC | 0.6377 | 0.7319 | +0.0941 [-0.0452, +0.2392] | 2000 |
| PubMedQA | Judge - G | 43 | PR-AUC | 0.4342 | 0.4611 | +0.0269 [-0.1622, +0.1921] | 2000 |
| PubMedQA | Judge - G | 44 | AUROC | 0.6205 | 0.7319 | +0.1114 [-0.0397, +0.2684] | 2000 |
| PubMedQA | Judge - G | 44 | PR-AUC | 0.4402 | 0.4611 | +0.0209 [-0.1954, +0.1896] | 2000 |
| PubMedQA | Judge - G+C | 42 | AUROC | 0.7377 | 0.7319 | -0.0058 [-0.1314, +0.1235] | 2000 |
| PubMedQA | Judge - G+C | 42 | PR-AUC | 0.5833 | 0.4611 | -0.1222 [-0.3082, +0.0788] | 2000 |
| PubMedQA | Judge - G+C | 43 | AUROC | 0.7362 | 0.7319 | -0.0043 [-0.1277, +0.1196] | 2000 |
| PubMedQA | Judge - G+C | 43 | PR-AUC | 0.5586 | 0.4611 | -0.0975 [-0.2836, +0.1017] | 2000 |
| PubMedQA | Judge - G+C | 44 | AUROC | 0.7002 | 0.7319 | +0.0317 [-0.0849, +0.1496] | 2000 |
| PubMedQA | Judge - G+C | 44 | PR-AUC | 0.4974 | 0.4611 | -0.0363 [-0.2232, +0.1319] | 2000 |
| CovidQA | Judge - G | 42 | AUROC | 0.6471 | 0.7809 | +0.1338 [-0.0306, +0.2914] | 2000 |
| CovidQA | Judge - G | 42 | PR-AUC | 0.3715 | 0.3839 | +0.0124 [-0.2291, +0.1997] | 2000 |
| CovidQA | Judge - G | 43 | AUROC | 0.6382 | 0.7809 | +0.1426 [-0.0311, +0.3109] | 2000 |
| CovidQA | Judge - G | 43 | PR-AUC | 0.3584 | 0.3839 | +0.0255 [-0.1865, +0.2425] | 2000 |
| CovidQA | Judge - G | 44 | AUROC | 0.4629 | 0.7809 | +0.3179 [+0.1269, +0.5034] | 2000 |
| CovidQA | Judge - G | 44 | PR-AUC | 0.1762 | 0.3839 | +0.2078 [+0.0638, +0.3904] | 2000 |
| CovidQA | Judge - G+C | 42 | AUROC | 0.5929 | 0.7809 | +0.1879 [-0.0157, +0.3963] | 2000 |
| CovidQA | Judge - G+C | 42 | PR-AUC | 0.3201 | 0.3839 | +0.0638 [-0.1708, +0.2714] | 2000 |
| CovidQA | Judge - G+C | 43 | AUROC | 0.6512 | 0.7809 | +0.1297 [-0.0358, +0.2919] | 2000 |
| CovidQA | Judge - G+C | 43 | PR-AUC | 0.3871 | 0.3839 | -0.0032 [-0.2112, +0.2155] | 2000 |
| CovidQA | Judge - G+C | 44 | AUROC | 0.5506 | 0.7809 | +0.2303 [+0.0278, +0.4402] | 2000 |
| CovidQA | Judge - G+C | 44 | PR-AUC | 0.3166 | 0.3839 | +0.0673 [-0.1359, +0.2849] | 2000 |
| MedHallu | Judge - G | 42 | AUROC | 0.5946 | 0.9281 | +0.3335 [+0.2190, +0.4527] | 2000 |
| MedHallu | Judge - G | 42 | PR-AUC | 0.6128 | 0.9095 | +0.2967 [+0.1499, +0.4088] | 2000 |
| MedHallu | Judge - G | 43 | AUROC | 0.6182 | 0.9281 | +0.3099 [+0.1968, +0.4232] | 2000 |
| MedHallu | Judge - G | 43 | PR-AUC | 0.6308 | 0.9095 | +0.2786 [+0.1410, +0.3991] | 2000 |
| MedHallu | Judge - G | 44 | AUROC | 0.5397 | 0.9281 | +0.3884 [+0.2735, +0.5090] | 2000 |
| MedHallu | Judge - G | 44 | PR-AUC | 0.5588 | 0.9095 | +0.3507 [+0.2223, +0.4605] | 2000 |
| MedHallu | Judge - G+C | 42 | AUROC | 0.9896 | 0.9281 | -0.0615 [-0.1153, -0.0172] | 2000 |
| MedHallu | Judge - G+C | 42 | PR-AUC | 0.9924 | 0.9095 | -0.0829 [-0.1503, -0.0344] | 2000 |
| MedHallu | Judge - G+C | 43 | AUROC | 0.9764 | 0.9281 | -0.0483 [-0.1030, -0.0006] | 2000 |
| MedHallu | Judge - G+C | 43 | PR-AUC | 0.9834 | 0.9095 | -0.0739 [-0.1381, -0.0260] | 2000 |
| MedHallu | Judge - G+C | 44 | AUROC | 0.9752 | 0.9281 | -0.0471 [-0.1012, +0.0012] | 2000 |
| MedHallu | Judge - G+C | 44 | PR-AUC | 0.9820 | 0.9095 | -0.0725 [-0.1390, -0.0248] | 2000 |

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
- Clinical rows are clean test rows; G, C, G+C and NLI predictions are taken from their existing files by row key, and each run's full-test PR-AUC and AUROC were checked against results/rq2 before restricting.
- Report git 76e3f83 (dirty=False).
