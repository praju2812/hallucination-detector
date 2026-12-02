# Paired cluster bootstrap: method differences on the same rows

Report git fb0e31f (dirty: False). Existing per-row predictions only; nothing rescored. Each method's point PR-AUC and AUROC was checked against results/rq2 or results/nli.

## How to read this

- Differences are **other minus reference** (NLI - G, NLI - G+C, C - G, G+C - G): positive means the other method scores higher.
- Percentile bootstrap over group_id clusters, B = 2000, RNG seed 0. One draw of groups per resample is shared by both methods (the pairing). The same seed is used for every comparison, so all comparisons within a source use identical resamples. Resamples with one class only are skipped (n_valid).
- **Multiplicity.** 32 intervals are computed (4 comparisons x 4 sources x 2 metrics, the seed-averaged intervals), with no multiplicity correction. 96 per-seed intervals (3 seeds x 32) are also shown as supporting detail and are not interpreted individually.
- **Primary cells, fixed before the run (30 Nov 2026):** AUROC for G+C - G and NLI - G, on clean PubMedQA and on RAGTruth test. All other cells are secondary and are reported without interpretation of single intervals.
- **Seeds.** Seed numbers are matched across experiments (C - G, G+C - G) only as a labelling convention: G, C and G+C are trained on different data, so seed 42 of one is not paired randomness with seed 42 of another. The seed-averaged CI does not depend on the matching. NLI is deterministic and needs no seed matching; NLI - G and NLI - G+C compare the one NLI score set with each seed.
- **Seed-averaged CI** = in each resample, mean over seeds of the other method's metric minus mean over seeds of the reference's. It reflects test-set sampling only, not training-seed variance; the per-seed mean +/- SD and the count of per-seed CIs excluding 0 show the seed variation.
- Clinical sources use the clean clinical test (data/clinical/test.jsonl); RAGTruth uses the RAGTruth rows of data/unified_v2/test.jsonl.

## Primary comparisons

| Comparison | Test set | Metric | Ref (mean of seeds) | Other | Diff, seed-averaged [95% CI] | Per-seed diff mean +/- SD | Per-seed CIs excluding 0 |
|---|---|---|---|---|---|---|---|
| G+C - G | PubMedQA (clean clinical test) | AUROC | 0.6007 | 0.7412 | +0.1406 [+0.0741, +0.2049] | +0.1406 +/- 0.0220 | 3 of 3 |
| NLI - G | PubMedQA (clean clinical test) | AUROC | 0.6007 | 0.6244 | +0.0237 [-0.0417, +0.0915] | +0.0237 +/- 0.0143 | 0 of 3 |
| G+C - G | RAGTruth (test, unified_v2) | AUROC | 0.7609 | 0.7851 | +0.0241 [+0.0096, +0.0394] | +0.0241 +/- 0.0167 | 2 of 3 |
| NLI - G | RAGTruth (test, unified_v2) | AUROC | 0.7609 | 0.7186 | -0.0424 [-0.0804, -0.0022] | -0.0424 +/- 0.0148 | 2 of 3 |

## PubMedQA (clean clinical test)

n = 522, positives = 148 (prevalence 0.284), groups = 261.

### Summary across seeds

| Comparison | Metric | Ref (mean of seeds) | Other | Diff, seed-averaged [95% CI] | n_valid | Per-seed diff mean +/- SD | Per-seed CIs excluding 0 | Cell |
|---|---|---|---|---|---|---|---|---|
| NLI - G | AUROC | 0.6007 | 0.6244 | +0.0237 [-0.0417, +0.0915] | 2000 | +0.0237 +/- 0.0143 | 0 of 3 | **primary** |
| NLI - G | PR-AUC | 0.3766 | 0.4116 | +0.0350 [-0.0433, +0.1126] | 2000 | +0.0350 +/- 0.0094 | 0 of 3 | secondary |
| NLI - G+C | AUROC | 0.7412 | 0.6244 | -0.1168 [-0.1931, -0.0415] | 2000 | -0.1168 +/- 0.0078 | 3 of 3 | secondary |
| NLI - G+C | PR-AUC | 0.5338 | 0.4116 | -0.1222 [-0.2166, -0.0300] | 2000 | -0.1222 +/- 0.0049 | 3 of 3 | secondary |
| C - G | AUROC | 0.6007 | 0.7128 | +0.1121 [+0.0464, +0.1770] | 2000 | +0.1121 +/- 0.0432 | 2 of 3 | secondary |
| C - G | PR-AUC | 0.3766 | 0.5078 | +0.1312 [+0.0474, +0.2085] | 2000 | +0.1312 +/- 0.0507 | 2 of 3 | secondary |
| G+C - G | AUROC | 0.6007 | 0.7412 | +0.1406 [+0.0741, +0.2049] | 2000 | +0.1406 +/- 0.0220 | 3 of 3 | **primary** |
| G+C - G | PR-AUC | 0.3766 | 0.5338 | +0.1572 [+0.0688, +0.2422] | 2000 | +0.1572 +/- 0.0135 | 3 of 3 | secondary |

### Per seed

Seed = the trained model's seed (for NLI comparisons, the seed of G or G+C).

| Comparison | Seed | Metric | Ref | Other | Diff [95% CI] | n_valid |
|---|---|---|---|---|---|---|
| NLI - G | 42 | AUROC | 0.6170 | 0.6244 | +0.0074 [-0.0591, +0.0782] | 2000 |
| NLI - G | 42 | PR-AUC | 0.3875 | 0.4116 | +0.0242 [-0.0554, +0.1020] | 2000 |
| NLI - G | 43 | AUROC | 0.5906 | 0.6244 | +0.0338 [-0.0397, +0.1052] | 2000 |
| NLI - G | 43 | PR-AUC | 0.3716 | 0.4116 | +0.0400 [-0.0458, +0.1186] | 2000 |
| NLI - G | 44 | AUROC | 0.5944 | 0.6244 | +0.0300 [-0.0455, +0.1043] | 2000 |
| NLI - G | 44 | PR-AUC | 0.3707 | 0.4116 | +0.0409 [-0.0447, +0.1231] | 2000 |
| NLI - G+C | 42 | AUROC | 0.7322 | 0.6244 | -0.1078 [-0.1919, -0.0285] | 2000 |
| NLI - G+C | 42 | PR-AUC | 0.5298 | 0.4116 | -0.1181 [-0.2180, -0.0212] | 2000 |
| NLI - G+C | 43 | AUROC | 0.7457 | 0.6244 | -0.1213 [-0.1998, -0.0422] | 2000 |
| NLI - G+C | 43 | PR-AUC | 0.5324 | 0.4116 | -0.1208 [-0.2215, -0.0244] | 2000 |
| NLI - G+C | 44 | AUROC | 0.7457 | 0.6244 | -0.1213 [-0.1966, -0.0475] | 2000 |
| NLI - G+C | 44 | PR-AUC | 0.5392 | 0.4116 | -0.1276 [-0.2280, -0.0332] | 2000 |
| C - G | 42 | AUROC | 0.6170 | 0.6795 | +0.0626 [-0.0145, +0.1433] | 2000 |
| C - G | 42 | PR-AUC | 0.3875 | 0.4609 | +0.0735 [-0.0184, +0.1699] | 2000 |
| C - G | 43 | AUROC | 0.5906 | 0.7224 | +0.1318 [+0.0569, +0.2089] | 2000 |
| C - G | 43 | PR-AUC | 0.3716 | 0.5403 | +0.1686 [+0.0717, +0.2579] | 2000 |
| C - G | 44 | AUROC | 0.5944 | 0.7365 | +0.1421 [+0.0715, +0.2113] | 2000 |
| C - G | 44 | PR-AUC | 0.3707 | 0.5223 | +0.1516 [+0.0550, +0.2403] | 2000 |
| G+C - G | 42 | AUROC | 0.6170 | 0.7322 | +0.1153 [+0.0412, +0.1847] | 2000 |
| G+C - G | 42 | PR-AUC | 0.3875 | 0.5298 | +0.1423 [+0.0482, +0.2364] | 2000 |
| G+C - G | 43 | AUROC | 0.5906 | 0.7457 | +0.1551 [+0.0844, +0.2251] | 2000 |
| G+C - G | 43 | PR-AUC | 0.3716 | 0.5324 | +0.1608 [+0.0620, +0.2568] | 2000 |
| G+C - G | 44 | AUROC | 0.5944 | 0.7457 | +0.1513 [+0.0806, +0.2275] | 2000 |
| G+C - G | 44 | PR-AUC | 0.3707 | 0.5392 | +0.1685 [+0.0708, +0.2643] | 2000 |

## CovidQA (clean clinical test)

n = 105, positives = 20 (prevalence 0.190), groups = 105.

### Summary across seeds

| Comparison | Metric | Ref (mean of seeds) | Other | Diff, seed-averaged [95% CI] | n_valid | Per-seed diff mean +/- SD | Per-seed CIs excluding 0 | Cell |
|---|---|---|---|---|---|---|---|---|
| NLI - G | AUROC | 0.5827 | 0.7065 | +0.1237 [-0.0440, +0.2825] | 2000 | +0.1237 +/- 0.1038 | 1 of 3 | secondary |
| NLI - G | PR-AUC | 0.3020 | 0.3006 | -0.0014 [-0.1422, +0.1591] | 2000 | -0.0014 +/- 0.1092 | 1 of 3 | secondary |
| NLI - G+C | AUROC | 0.5982 | 0.7065 | +0.1082 [-0.0715, +0.2925] | 2000 | +0.1082 +/- 0.0505 | 0 of 3 | secondary |
| NLI - G+C | PR-AUC | 0.3413 | 0.3006 | -0.0407 [-0.2154, +0.1420] | 2000 | -0.0407 +/- 0.0397 | 0 of 3 | secondary |
| C - G | AUROC | 0.5827 | 0.5563 | -0.0265 [-0.1568, +0.1057] | 2000 | -0.0265 +/- 0.1346 | 0 of 3 | secondary |
| C - G | PR-AUC | 0.3020 | 0.3010 | -0.0010 [-0.1407, +0.1320] | 2000 | -0.0010 +/- 0.1560 | 1 of 3 | secondary |
| G+C - G | AUROC | 0.5827 | 0.5982 | +0.0155 [-0.0990, +0.1253] | 2000 | +0.0155 +/- 0.0709 | 0 of 3 | secondary |
| G+C - G | PR-AUC | 0.3020 | 0.3413 | +0.0393 [-0.1000, +0.1875] | 2000 | +0.0393 +/- 0.0964 | 1 of 3 | secondary |

### Per seed

Seed = the trained model's seed (for NLI comparisons, the seed of G or G+C).

| Comparison | Seed | Metric | Ref | Other | Diff [95% CI] | n_valid |
|---|---|---|---|---|---|---|
| NLI - G | 42 | AUROC | 0.6471 | 0.7065 | +0.0594 [-0.1193, +0.2375] | 2000 |
| NLI - G | 42 | PR-AUC | 0.3715 | 0.3006 | -0.0709 [-0.2866, +0.1154] | 2000 |
| NLI - G | 43 | AUROC | 0.6382 | 0.7065 | +0.0682 [-0.1197, +0.2429] | 2000 |
| NLI - G | 43 | PR-AUC | 0.3584 | 0.3006 | -0.0578 [-0.2379, +0.1283] | 2000 |
| NLI - G | 44 | AUROC | 0.4629 | 0.7065 | +0.2435 [+0.0561, +0.4319] | 2000 |
| NLI - G | 44 | PR-AUC | 0.1762 | 0.3006 | +0.1245 [+0.0092, +0.2911] | 2000 |
| NLI - G+C | 42 | AUROC | 0.5929 | 0.7065 | +0.1135 [-0.0937, +0.3269] | 2000 |
| NLI - G+C | 42 | PR-AUC | 0.3201 | 0.3006 | -0.0195 [-0.2322, +0.1760] | 2000 |
| NLI - G+C | 43 | AUROC | 0.6512 | 0.7065 | +0.0553 [-0.1098, +0.2283] | 2000 |
| NLI - G+C | 43 | PR-AUC | 0.3871 | 0.3006 | -0.0865 [-0.2749, +0.1123] | 2000 |
| NLI - G+C | 44 | AUROC | 0.5506 | 0.7065 | +0.1559 [-0.0610, +0.3752] | 2000 |
| NLI - G+C | 44 | PR-AUC | 0.3166 | 0.3006 | -0.0160 [-0.1936, +0.1746] | 2000 |
| C - G | 42 | AUROC | 0.6471 | 0.4735 | -0.1735 [-0.3742, +0.0241] | 2000 |
| C - G | 42 | PR-AUC | 0.3715 | 0.2059 | -0.1656 [-0.3829, +0.0240] | 2000 |
| C - G | 43 | AUROC | 0.6382 | 0.6418 | +0.0035 [-0.1538, +0.1578] | 2000 |
| C - G | 43 | PR-AUC | 0.3584 | 0.3764 | +0.0179 [-0.1894, +0.2314] | 2000 |
| C - G | 44 | AUROC | 0.4629 | 0.5535 | +0.0906 [-0.0789, +0.2619] | 2000 |
| C - G | 44 | PR-AUC | 0.1762 | 0.3208 | +0.1446 [+0.0088, +0.3118] | 2000 |
| G+C - G | 42 | AUROC | 0.6471 | 0.5929 | -0.0541 [-0.2167, +0.1039] | 2000 |
| G+C - G | 42 | PR-AUC | 0.3715 | 0.3201 | -0.0513 [-0.2447, +0.1366] | 2000 |
| G+C - G | 43 | AUROC | 0.6382 | 0.6512 | +0.0129 [-0.1423, +0.1623] | 2000 |
| G+C - G | 43 | PR-AUC | 0.3584 | 0.3871 | +0.0287 [-0.1658, +0.2197] | 2000 |
| G+C - G | 44 | AUROC | 0.4629 | 0.5506 | +0.0876 [-0.1060, +0.2918] | 2000 |
| G+C - G | 44 | PR-AUC | 0.1762 | 0.3166 | +0.1405 [+0.0128, +0.3090] | 2000 |

## MedHallu (clean clinical test)

n = 1998, positives = 999 (prevalence 0.500), groups = 999.

### Summary across seeds

| Comparison | Metric | Ref (mean of seeds) | Other | Diff, seed-averaged [95% CI] | n_valid | Per-seed diff mean +/- SD | Per-seed CIs excluding 0 | Cell |
|---|---|---|---|---|---|---|---|---|
| NLI - G | AUROC | 0.5700 | 0.6392 | +0.0692 [+0.0452, +0.0928] | 2000 | +0.0692 +/- 0.0839 | 1 of 3 | secondary |
| NLI - G | PR-AUC | 0.5792 | 0.5989 | +0.0198 [-0.0060, +0.0444] | 2000 | +0.0198 +/- 0.0890 | 2 of 3 | secondary |
| NLI - G+C | AUROC | 0.9891 | 0.6392 | -0.3499 [-0.3724, -0.3269] | 2000 | -0.3499 +/- 0.0016 | 3 of 3 | secondary |
| NLI - G+C | PR-AUC | 0.9911 | 0.5989 | -0.3922 [-0.4147, -0.3666] | 2000 | -0.3922 +/- 0.0008 | 3 of 3 | secondary |
| C - G | AUROC | 0.5700 | 0.9840 | +0.4140 [+0.3977, +0.4302] | 2000 | +0.4140 +/- 0.0884 | 3 of 3 | secondary |
| C - G | PR-AUC | 0.5792 | 0.9862 | +0.4070 [+0.3909, +0.4204] | 2000 | +0.4070 +/- 0.0927 | 3 of 3 | secondary |
| G+C - G | AUROC | 0.5700 | 0.9891 | +0.4191 [+0.4030, +0.4354] | 2000 | +0.4191 +/- 0.0850 | 3 of 3 | secondary |
| G+C - G | PR-AUC | 0.5792 | 0.9911 | +0.4119 [+0.3958, +0.4250] | 2000 | +0.4119 +/- 0.0898 | 3 of 3 | secondary |

### Per seed

Seed = the trained model's seed (for NLI comparisons, the seed of G or G+C).

| Comparison | Seed | Metric | Ref | Other | Diff [95% CI] | n_valid |
|---|---|---|---|---|---|---|
| NLI - G | 42 | AUROC | 0.6177 | 0.6392 | +0.0215 [-0.0064, +0.0494] | 2000 |
| NLI - G | 42 | PR-AUC | 0.6271 | 0.5989 | -0.0282 [-0.0605, +0.0019] | 2000 |
| NLI - G | 43 | AUROC | 0.6192 | 0.6392 | +0.0201 [-0.0078, +0.0479] | 2000 |
| NLI - G | 43 | PR-AUC | 0.6339 | 0.5989 | -0.0350 [-0.0638, -0.0065] | 2000 |
| NLI - G | 44 | AUROC | 0.4731 | 0.6392 | +0.1661 [+0.1437, +0.1885] | 2000 |
| NLI - G | 44 | PR-AUC | 0.4765 | 0.5989 | +0.1225 [+0.0978, +0.1464] | 2000 |
| NLI - G+C | 42 | AUROC | 0.9897 | 0.6392 | -0.3504 [-0.3728, -0.3274] | 2000 |
| NLI - G+C | 42 | PR-AUC | 0.9910 | 0.5989 | -0.3921 [-0.4145, -0.3669] | 2000 |
| NLI - G+C | 43 | AUROC | 0.9873 | 0.6392 | -0.3481 [-0.3710, -0.3252] | 2000 |
| NLI - G+C | 43 | PR-AUC | 0.9903 | 0.5989 | -0.3914 [-0.4138, -0.3659] | 2000 |
| NLI - G+C | 44 | AUROC | 0.9903 | 0.6392 | -0.3511 [-0.3736, -0.3280] | 2000 |
| NLI - G+C | 44 | PR-AUC | 0.9919 | 0.5989 | -0.3930 [-0.4156, -0.3676] | 2000 |
| C - G | 42 | AUROC | 0.6177 | 0.9736 | +0.3559 [+0.3338, +0.3768] | 2000 |
| C - G | 42 | PR-AUC | 0.6271 | 0.9765 | +0.3494 [+0.3243, +0.3699] | 2000 |
| C - G | 43 | AUROC | 0.6192 | 0.9896 | +0.3704 [+0.3491, +0.3911] | 2000 |
| C - G | 43 | PR-AUC | 0.6339 | 0.9917 | +0.3577 [+0.3358, +0.3776] | 2000 |
| C - G | 44 | AUROC | 0.4731 | 0.9889 | +0.5158 [+0.5011, +0.5298] | 2000 |
| C - G | 44 | PR-AUC | 0.4765 | 0.9903 | +0.5139 [+0.5013, +0.5233] | 2000 |
| G+C - G | 42 | AUROC | 0.6177 | 0.9897 | +0.3719 [+0.3503, +0.3932] | 2000 |
| G+C - G | 42 | PR-AUC | 0.6271 | 0.9910 | +0.3639 [+0.3397, +0.3846] | 2000 |
| G+C - G | 43 | AUROC | 0.6192 | 0.9873 | +0.3681 [+0.3471, +0.3895] | 2000 |
| G+C - G | 43 | PR-AUC | 0.6339 | 0.9903 | +0.3564 [+0.3344, +0.3760] | 2000 |
| G+C - G | 44 | AUROC | 0.4731 | 0.9903 | +0.5172 [+0.5023, +0.5314] | 2000 |
| G+C - G | 44 | PR-AUC | 0.4765 | 0.9919 | +0.5155 [+0.5033, +0.5252] | 2000 |

## RAGTruth (test, unified_v2)

n = 1800, positives = 364 (prevalence 0.202), groups = 300.

### Summary across seeds

| Comparison | Metric | Ref (mean of seeds) | Other | Diff, seed-averaged [95% CI] | n_valid | Per-seed diff mean +/- SD | Per-seed CIs excluding 0 | Cell |
|---|---|---|---|---|---|---|---|---|
| NLI - G | AUROC | 0.7609 | 0.7186 | -0.0424 [-0.0804, -0.0022] | 2000 | -0.0424 +/- 0.0148 | 2 of 3 | **primary** |
| NLI - G | PR-AUC | 0.4813 | 0.3919 | -0.0894 [-0.1521, -0.0247] | 2000 | -0.0894 +/- 0.0280 | 2 of 3 | secondary |
| NLI - G+C | AUROC | 0.7851 | 0.7186 | -0.0665 [-0.1042, -0.0286] | 2000 | -0.0665 +/- 0.0042 | 3 of 3 | secondary |
| NLI - G+C | PR-AUC | 0.4934 | 0.3919 | -0.1015 [-0.1625, -0.0394] | 2000 | -0.1015 +/- 0.0162 | 3 of 3 | secondary |
| C - G | AUROC | 0.7609 | 0.5496 | -0.2113 [-0.2490, -0.1749] | 2000 | -0.2113 +/- 0.0378 | 3 of 3 | secondary |
| C - G | PR-AUC | 0.4813 | 0.2281 | -0.2532 [-0.3113, -0.1929] | 2000 | -0.2532 +/- 0.0467 | 3 of 3 | secondary |
| G+C - G | AUROC | 0.7609 | 0.7851 | +0.0241 [+0.0096, +0.0394] | 2000 | +0.0241 +/- 0.0167 | 2 of 3 | **primary** |
| G+C - G | PR-AUC | 0.4813 | 0.4934 | +0.0121 [-0.0192, +0.0453] | 2000 | +0.0121 +/- 0.0418 | 1 of 3 | secondary |

### Per seed

Seed = the trained model's seed (for NLI comparisons, the seed of G or G+C).

| Comparison | Seed | Metric | Ref | Other | Diff [95% CI] | n_valid |
|---|---|---|---|---|---|---|
| NLI - G | 42 | AUROC | 0.7696 | 0.7186 | -0.0510 [-0.0892, -0.0109] | 2000 |
| NLI - G | 42 | PR-AUC | 0.4992 | 0.3919 | -0.1073 [-0.1720, -0.0387] | 2000 |
| NLI - G | 43 | AUROC | 0.7693 | 0.7186 | -0.0507 [-0.0905, -0.0092] | 2000 |
| NLI - G | 43 | PR-AUC | 0.4957 | 0.3919 | -0.1037 [-0.1698, -0.0353] | 2000 |
| NLI - G | 44 | AUROC | 0.7439 | 0.7186 | -0.0253 [-0.0645, +0.0142] | 2000 |
| NLI - G | 44 | PR-AUC | 0.4491 | 0.3919 | -0.0571 [-0.1220, +0.0078] | 2000 |
| NLI - G+C | 42 | AUROC | 0.7881 | 0.7186 | -0.0695 [-0.1066, -0.0317] | 2000 |
| NLI - G+C | 42 | PR-AUC | 0.4756 | 0.3919 | -0.0837 [-0.1528, -0.0192] | 2000 |
| NLI - G+C | 43 | AUROC | 0.7803 | 0.7186 | -0.0617 [-0.1018, -0.0216] | 2000 |
| NLI - G+C | 43 | PR-AUC | 0.4976 | 0.3919 | -0.1057 [-0.1711, -0.0404] | 2000 |
| NLI - G+C | 44 | AUROC | 0.7869 | 0.7186 | -0.0683 [-0.1070, -0.0288] | 2000 |
| NLI - G+C | 44 | PR-AUC | 0.5071 | 0.3919 | -0.1152 [-0.1757, -0.0508] | 2000 |
| C - G | 42 | AUROC | 0.7696 | 0.5192 | -0.2504 [-0.2958, -0.2019] | 2000 |
| C - G | 42 | PR-AUC | 0.4992 | 0.2035 | -0.2957 [-0.3593, -0.2279] | 2000 |
| C - G | 43 | AUROC | 0.7693 | 0.5608 | -0.2085 [-0.2524, -0.1648] | 2000 |
| C - G | 43 | PR-AUC | 0.4957 | 0.2350 | -0.2606 [-0.3236, -0.1915] | 2000 |
| C - G | 44 | AUROC | 0.7439 | 0.5688 | -0.1751 [-0.2172, -0.1350] | 2000 |
| C - G | 44 | PR-AUC | 0.4491 | 0.2459 | -0.2032 [-0.2636, -0.1410] | 2000 |
| G+C - G | 42 | AUROC | 0.7696 | 0.7881 | +0.0185 [+0.0000, +0.0366] | 2000 |
| G+C - G | 42 | PR-AUC | 0.4992 | 0.4756 | -0.0237 [-0.0653, +0.0216] | 2000 |
| G+C - G | 43 | AUROC | 0.7693 | 0.7803 | +0.0110 [-0.0108, +0.0325] | 2000 |
| G+C - G | 43 | PR-AUC | 0.4957 | 0.4976 | +0.0019 [-0.0365, +0.0420] | 2000 |
| G+C - G | 44 | AUROC | 0.7439 | 0.7869 | +0.0430 [+0.0228, +0.0636] | 2000 |
| G+C - G | 44 | PR-AUC | 0.4491 | 0.5071 | +0.0581 [+0.0154, +0.0991] | 2000 |
