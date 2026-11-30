# RQ2: G, C and G+C

Runs: G 3, C 3, G+C 3. Cells: mean ± sample SD across seeds; the last two columns are differences of means. Own threshold = the one each run was selected with: G on RAGTruth validation, C and G+C on pooled PubMedQA + CovidQA clean validation. Headline clinical test set = clean.

## Training data

Data-volume confound: C and G+C train on more rows than G, so a difference between experiments mixes the kind of data with the amount.

| experiment | training files | rows | positives (prevalence) | per source: rows (positives) | rows vs G |
|---|---|---|---|---|---|
| G | data/unified_v2/train.jsonl | 25,008 | 10,850 (43.4%) | RAGTruth 8,808 (2,750); HaluEval 16,200 (8,100) | 1.00x |
| C | data/clinical/train.jsonl.gz | 37,114 | 13,119 (35.3%) | PubMedQA 19,600 (4,803); CovidQA 1,252 (185); MedHallu 16,262 (8,131) | 1.48x |
| G+C | data/unified_v2/train.jsonl, data/clinical/train.jsonl.gz | 62,122 | 23,969 (38.6%) | RAGTruth 8,808 (2,750); HaluEval 16,200 (8,100); PubMedQA 19,600 (4,803); CovidQA 1,252 (185); MedHallu 16,262 (8,131) | 2.48x |

## Runs

| run folder | experiment | seed | git sha | dirty | device | own threshold (tuned on) | RAGTruth-val threshold | thr (b) PubMedQA | thr (b) CovidQA (pooled) | thr (b) MedHallu | warmup steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| run_seed42_20261120_225509 | G | 42 | 266b0b3 | False | Tesla T4 | 0.20 (ragtruth) | 0.20 | 0.05 | 0.05 | 0.05 | 375 (computed by the report; not recorded by the run) |
| run_seed43_20261121_000845 | G | 43 | 266b0b3 | False | Tesla T4 | 0.35 (ragtruth) | 0.35 | 0.05 | 0.05 | 0.05 | 375 (computed by the report; not recorded by the run) |
| run_seed44_20261121_012213 | G | 44 | 266b0b3 | False | Tesla T4 | 0.20 (ragtruth) | 0.20 | 0.05 | 0.05 | 0.05 | 375 (computed by the report; not recorded by the run) |
| run_seed42_20261124_184829 | C | 42 | 525c33c | False | Tesla T4 | 0.20 (ragbench_pubmedqa, ragbench_covidqa) | 0.05 | 0.20 | 0.20 | 0.40 | 556 |
| run_seed43_20261124_204658 | C | 43 | 525c33c | False | Tesla T4 | 0.10 (ragbench_pubmedqa, ragbench_covidqa) | 0.05 | 0.15 | 0.10 | 0.45 | 556 |
| run_seed44_20261124_224636 | C | 44 | 525c33c | False | Tesla T4 | 0.10 (ragbench_pubmedqa, ragbench_covidqa) | 0.05 | 0.10 | 0.10 | 0.65 | 556 |
| run_seed42_20261125_190129 | G+C | 42 | 525c33c | False | Tesla T4 | 0.15 (ragbench_pubmedqa, ragbench_covidqa) | 0.15 | 0.10 | 0.15 | 0.70 | 931 |
| run_seed43_20261125_220828 | G+C | 43 | 525c33c | False | Tesla T4 | 0.15 (ragbench_pubmedqa, ragbench_covidqa) | 0.35 | 0.10 | 0.15 | 0.45 | 931 |
| run_seed44_20261126_011515 | G+C | 44 | 525c33c | False | Tesla T4 | 0.10 (ragbench_pubmedqa, ragbench_covidqa) | 0.25 | 0.10 | 0.10 | 0.85 | 931 |

## General test (does clinical training data cost general performance?)

### PR-AUC

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| RAGTruth | 20.2% (364 / 1800) | 0.4813 ± 0.0280 | 0.2281 ± 0.0220 | 0.4934 ± 0.0162 | -0.2532 | +0.0121 |
| HaluEval | 50.0% (1000 / 2000) | 0.9993 ± 0.0002 | 0.7007 ± 0.0335 | 0.9992 ± 0.0001 | -0.2986 | -0.0000 |

### AUROC

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| RAGTruth | 20.2% (364 / 1800) | 0.7609 ± 0.0148 | 0.5496 ± 0.0267 | 0.7851 ± 0.0042 | -0.2113 | +0.0241 |
| HaluEval | 50.0% (1000 / 2000) | 0.9990 ± 0.0004 | 0.6936 ± 0.0290 | 0.9990 ± 0.0001 | -0.3055 | -0.0000 |

### F1 @ own threshold

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| RAGTruth | 20.2% (364 / 1800) | 0.4674 ± 0.0158 | 0.2831 ± 0.0494 | 0.4697 ± 0.0214 | -0.1843 | +0.0023 |
| HaluEval | 50.0% (1000 / 2000) | 0.9925 ± 0.0005 | 0.6731 ± 0.0167 | 0.9932 ± 0.0003 | -0.3194 | +0.0007 |

### F1 @ RAGTruth-val threshold

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| RAGTruth | 20.2% (364 / 1800) | 0.4674 ± 0.0158 | 0.3406 ± 0.0031 | 0.5053 ± 0.0102 | -0.1267 | +0.0379 |
| HaluEval | 50.0% (1000 / 2000) | 0.9925 ± 0.0005 | 0.6663 ± 0.0068 | 0.9932 ± 0.0003 | -0.3262 | +0.0007 |

## Clean clinical test (headline)

### PR-AUC

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 28.4% (148 / 522) | 0.3766 ± 0.0094 | 0.5078 ± 0.0416 | 0.5338 ± 0.0049 | +0.1312 | +0.1572 |
| CovidQA | 19.0% (20 / 105) | 0.3020 ± 0.1092 | 0.3010 ± 0.0869 | 0.3413 ± 0.0397 | -0.0010 | +0.0393 |
| MedHallu | 50.0% (999 / 1998) | 0.5792 ± 0.0890 | 0.9862 ± 0.0084 | 0.9911 ± 0.0008 | +0.4070 | +0.4119 |

### AUROC

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 28.4% (148 / 522) | 0.6007 ± 0.0143 | 0.7128 ± 0.0297 | 0.7412 ± 0.0078 | +0.1121 | +0.1406 |
| CovidQA | 19.0% (20 / 105) | 0.5827 ± 0.1038 | 0.5563 ± 0.0842 | 0.5982 ± 0.0505 | -0.0265 | +0.0155 |
| MedHallu | 50.0% (999 / 1998) | 0.5700 ± 0.0839 | 0.9840 ± 0.0090 | 0.9891 ± 0.0016 | +0.4140 | +0.4191 |

### F1 @ own threshold

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 28.4% (148 / 522) | 0.4406 ± 0.0200 | 0.5344 ± 0.0298 | 0.5459 ± 0.0125 | +0.0938 | +0.1053 |
| CovidQA | 19.0% (20 / 105) | 0.3054 ± 0.0722 | 0.3091 ± 0.1012 | 0.3091 ± 0.0770 | +0.0037 | +0.0037 |
| MedHallu | 50.0% (999 / 1998) | 0.5870 ± 0.0681 | 0.9423 ± 0.0241 | 0.9589 ± 0.0031 | +0.3553 | +0.3719 |

### F1 @ threshold (b), reporting only

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 28.4% (148 / 522) | 0.4526 ± 0.0064 | 0.5401 ± 0.0356 | 0.5430 ± 0.0069 | +0.0875 | +0.0904 |
| CovidQA | 19.0% (20 / 105) | 0.3423 ± 0.0156 | 0.3091 ± 0.1012 | 0.3091 ± 0.0770 | -0.0333 | -0.0333 |
| MedHallu | 50.0% (999 / 1998) | 0.6493 ± 0.0055 | 0.9412 ± 0.0239 | 0.9521 ± 0.0022 | +0.2919 | +0.3028 |

## Full clinical test (contamination contrast)

Rows sharing a question or an 8+ word passage with training data (removed from clean test): PubMedQA 1,928 of 2,450; CovidQA 141 of 246; MedHallu 2 of 2,000. C and G+C trained on clinical train, so on these rows they may have seen the passage; G did not.

### PR-AUC

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 29.6% (725 / 2450) | 0.3652 ± 0.0025 | 0.4739 ± 0.0158 | 0.5046 ± 0.0116 | +0.1086 | +0.1394 |
| CovidQA | 15.9% (39 / 246) | 0.2366 ± 0.0768 | 0.2633 ± 0.0451 | 0.3053 ± 0.0272 | +0.0267 | +0.0687 |
| MedHallu | 50.0% (1000 / 2000) | 0.5792 ± 0.0891 | 0.9862 ± 0.0084 | 0.9911 ± 0.0008 | +0.4070 | +0.4119 |

### AUROC

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 29.6% (725 / 2450) | 0.5765 ± 0.0104 | 0.6994 ± 0.0125 | 0.7190 ± 0.0064 | +0.1229 | +0.1425 |
| CovidQA | 15.9% (39 / 246) | 0.5595 ± 0.0928 | 0.5748 ± 0.0746 | 0.6314 ± 0.0391 | +0.0154 | +0.0719 |
| MedHallu | 50.0% (1000 / 2000) | 0.5701 ± 0.0840 | 0.9840 ± 0.0090 | 0.9891 ± 0.0016 | +0.4140 | +0.4190 |

### F1 @ own threshold

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 29.6% (725 / 2450) | 0.4280 ± 0.0252 | 0.5271 ± 0.0106 | 0.5385 ± 0.0040 | +0.0991 | +0.1105 |
| CovidQA | 15.9% (39 / 246) | 0.2677 ± 0.0637 | 0.2980 ± 0.0509 | 0.3460 ± 0.0354 | +0.0303 | +0.0784 |
| MedHallu | 50.0% (1000 / 2000) | 0.5871 ± 0.0680 | 0.9424 ± 0.0240 | 0.9590 ± 0.0031 | +0.3553 | +0.3719 |

### F1 @ threshold (b), reporting only

| source | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| PubMedQA | 29.6% (725 / 2450) | 0.4577 ± 0.0039 | 0.5298 ± 0.0145 | 0.5420 ± 0.0016 | +0.0721 | +0.0843 |
| CovidQA | 15.9% (39 / 246) | 0.2840 ± 0.0244 | 0.2980 ± 0.0509 | 0.3460 ± 0.0354 | +0.0140 | +0.0621 |
| MedHallu | 50.0% (1000 / 2000) | 0.6493 ± 0.0055 | 0.9413 ± 0.0239 | 0.9522 ± 0.0022 | +0.2920 | +0.3029 |

## MedHallu by difficulty (clean test)

### PR-AUC

| difficulty | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| easy | 50.0% (274 / 548) | 0.5938 ± 0.1019 | 0.9848 ± 0.0111 | 0.9898 ± 0.0023 | +0.3910 | +0.3960 |
| medium | 50.0% (317 / 634) | 0.5861 ± 0.0824 | 0.9858 ± 0.0073 | 0.9910 ± 0.0015 | +0.3997 | +0.4049 |
| hard | 50.0% (408 / 816) | 0.5699 ± 0.0871 | 0.9875 ± 0.0078 | 0.9920 ± 0.0003 | +0.4176 | +0.4222 |

### F1 @ own threshold

| difficulty | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| easy | 50.0% (274 / 548) | 0.5906 ± 0.0846 | 0.9436 ± 0.0259 | 0.9663 ± 0.0011 | +0.3531 | +0.3758 |
| medium | 50.0% (317 / 634) | 0.5980 ± 0.0554 | 0.9416 ± 0.0204 | 0.9531 ± 0.0043 | +0.3436 | +0.3551 |
| hard | 50.0% (408 / 816) | 0.5758 ± 0.0683 | 0.9420 ± 0.0261 | 0.9585 ± 0.0065 | +0.3662 | +0.3827 |

## MedHallu by category (clean test)

### PR-AUC

| category | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| Incomplete Information | 50.0% (212 / 424) | 0.5736 ± 0.0790 | 0.9840 ± 0.0133 | 0.9948 ± 0.0013 | +0.4104 | +0.4212 |
| Mechanism and Pathway Misattribution | 50.0% (33 / 66) | 0.7022 ± 0.1339 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.2978 | +0.2978 |
| Methodological and Evidence Fabrication | 50.0% (3 / 6) | 0.7981 ± 0.1843 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | +0.2019 | +0.2019 |
| Misinterpretation of #Question# | 50.0% (751 / 1502) | 0.5758 ± 0.0899 | 0.9862 ± 0.0077 | 0.9897 ± 0.0008 | +0.4105 | +0.4139 |

### F1 @ own threshold

| category | prevalence (n_pos / n) | G | C | G+C | C - G | G+C - G |
|---|---|---|---|---|---|---|
| Incomplete Information | 50.0% (212 / 424) | 0.5858 ± 0.0560 | 0.9379 ± 0.0339 | 0.9643 ± 0.0021 | +0.3521 | +0.3785 |
| Mechanism and Pathway Misattribution | 50.0% (33 / 66) | 0.6765 ± 0.0845 | 0.9802 ± 0.0084 | 1.0000 ± 0.0000 | +0.3037 | +0.3235 |
| Methodological and Evidence Fabrication | 50.0% (3 / 6) | 0.6349 ± 0.0550 | 0.8571 ± 0.0000 | 1.0000 ± 0.0000 | +0.2222 | +0.3651 |
| Misinterpretation of #Question# | 50.0% (751 / 1502) | 0.5825 ± 0.0709 | 0.9422 ± 0.0222 | 0.9555 ± 0.0041 | +0.3597 | +0.3729 |

## CovidQA bootstrap 95% CIs (per run)

Percentile bootstrap over group_id clusters (CovidQA), thresholds fixed; full-test breakdowns for MedHallu are in each run's metrics.json.

| experiment | run | seed | test set | PR-AUC [95% CI] | AUROC [95% CI] | F1 @ own threshold [95% CI] | groups |
|---|---|---|---|---|---|---|---|
| G | run_seed42_20261120_225509 | 42 | Clean | 0.3715 [0.2134, 0.6125] | 0.6471 [0.5098, 0.7793] | 0.3750 [0.1481, 0.5789] | 105 |
| G | run_seed43_20261121_000845 | 43 | Clean | 0.3584 [0.1966, 0.5645] | 0.6382 [0.5090, 0.7676] | 0.3103 [0.1599, 0.4615] | 105 |
| G | run_seed44_20261121_012213 | 44 | Clean | 0.1762 [0.1127, 0.2914] | 0.4629 [0.3322, 0.5913] | 0.2308 [0.1096, 0.3596] | 105 |
| C | run_seed42_20261124_184829 | 42 | Clean | 0.2059 [0.1229, 0.3714] | 0.4735 [0.3330, 0.6179] | 0.2000 [0.0488, 0.3509] | 105 |
| C | run_seed43_20261124_204658 | 43 | Clean | 0.3764 [0.2066, 0.5839] | 0.6418 [0.4937, 0.7821] | 0.4000 [0.1875, 0.5769] | 105 |
| C | run_seed44_20261124_224636 | 44 | Clean | 0.3208 [0.1693, 0.5274] | 0.5535 [0.3959, 0.7087] | 0.3273 [0.1622, 0.4872] | 105 |
| G+C | run_seed42_20261125_190129 | 42 | Clean | 0.3201 [0.1759, 0.5455] | 0.5929 [0.4318, 0.7460] | 0.3889 [0.1714, 0.5833] | 105 |
| G+C | run_seed43_20261125_220828 | 43 | Clean | 0.3871 [0.2104, 0.5930] | 0.6512 [0.5079, 0.7854] | 0.3030 [0.0833, 0.5000] | 105 |
| G+C | run_seed44_20261126_011515 | 44 | Clean | 0.3166 [0.1737, 0.5295] | 0.5506 [0.3856, 0.7177] | 0.2353 [0.0606, 0.4211] | 105 |
| G | run_seed42_20261120_225509 | 42 | Full | 0.3019 [0.1934, 0.4642] | 0.6196 [0.5107, 0.7221] | 0.3333 [0.1702, 0.4815] | 244 |
| G | run_seed43_20261121_000845 | 43 | Full | 0.2559 [0.1595, 0.3865] | 0.6062 [0.5106, 0.6979] | 0.2636 [0.1613, 0.3650] | 244 |
| G | run_seed44_20261121_012213 | 44 | Full | 0.1520 [0.1056, 0.2430] | 0.4526 [0.3502, 0.5566] | 0.2061 [0.1205, 0.2889] | 244 |
| C | run_seed42_20261124_184829 | 42 | Full | 0.2125 [0.1275, 0.3269] | 0.5034 [0.3947, 0.6073] | 0.2462 [0.1475, 0.3429] | 244 |
| C | run_seed43_20261124_204658 | 43 | Full | 0.2988 [0.1953, 0.4500] | 0.6523 [0.5548, 0.7541] | 0.3478 [0.2174, 0.4717] | 244 |
| C | run_seed44_20261124_224636 | 44 | Full | 0.2787 [0.1720, 0.4267] | 0.5688 [0.4573, 0.6769] | 0.3000 [0.1897, 0.4030] | 244 |
| G+C | run_seed42_20261125_190129 | 42 | Full | 0.3009 [0.1928, 0.4709] | 0.6092 [0.4992, 0.7181] | 0.3714 [0.2222, 0.5135] | 244 |
| G+C | run_seed43_20261125_220828 | 43 | Full | 0.3344 [0.2215, 0.4919] | 0.6766 [0.5755, 0.7706] | 0.3611 [0.2105, 0.5000] | 244 |
| G+C | run_seed44_20261126_011515 | 44 | Full | 0.2806 [0.1818, 0.4322] | 0.6084 [0.4957, 0.7235] | 0.3056 [0.1667, 0.4444] | 244 |

## Notes

- With 3 seeds, differences below about 0.05 PR-AUC are not resolvable; they are reported, not interpreted. Seeds are not paired across experiments (different data), so no paired test is used.
- Own threshold: G = RAGTruth validation (Phase 2); C and G+C = pooled PubMedQA + CovidQA clean validation (one F1 grid over both; MedHallu never used for selection or this threshold).
- Threshold (b): reporting only. Tuned per source on clean clinical validation for every model, as in RQ1 (CovidQA pooled with PubMedQA; MedHallu on MedHallu validation).
- RAGTruth-val threshold: tuned on each run's RAGTruth validation predictions (scored, never used for selection in C and G+C). For G it equals the own threshold.
- Clean clinical test predictions are taken from the test_full predictions by row key (no row scored twice).
- G's clinical numbers come from results/rq1 (scored locally from the Phase 2 checkpoints); C and G+C's come from the training run's own predictions.jsonl (scored on Kaggle).
