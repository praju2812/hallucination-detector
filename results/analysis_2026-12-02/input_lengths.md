# Encoded input length per split and source

Untruncated encoded length (tokens) as the training encoder counts it; window = 1,024 tokens. Clinical `test` is the clean test set; `test_full` is the full official test set. mean + 2 SD uses the sample SD (n - 1); p95 uses linear interpolation.

| dataset | split | source | n | mean + 2 SD | p95 | % over 1,024 |
|---|---|---|---|---|---|---|
| general | train | halueval | 16200 | 200.9 | 194.0 | 0.00 |
| general | train | ragtruth | 8808 | 1445.8 | 1518.0 | 14.50 |
| general | train | all sources | 25008 | 1020.8 | 1034.6 | 5.11 |
| general | val | halueval | 1800 | 201.9 | 200.0 | 0.00 |
| general | val | ragtruth | 984 | 1360.0 | 1513.5 | 10.47 |
| general | val | all sources | 2784 | 949.3 | 799.8 | 3.70 |
| general | test | halueval | 2000 | 196.4 | 190.0 | 0.00 |
| general | test | ragtruth | 1800 | 1415.2 | 1497.3 | 14.94 |
| general | test | all sources | 3800 | 1126.5 | 1230.2 | 7.08 |
| clinical | train | medhallu | 16262 | 565.8 | 536.0 | 0.01 |
| clinical | train | ragbench_covidqa | 1252 | 821.7 | 745.0 | 0.00 |
| clinical | train | ragbench_pubmedqa | 19600 | 919.9 | 879.0 | 1.01 |
| clinical | train | all sources | 37114 | 840.1 | 811.0 | 0.53 |
| clinical | val | medhallu | 1738 | 572.3 | 546.0 | 0.00 |
| clinical | val | ragbench_covidqa | 88 | 823.7 | 727.1 | 0.00 |
| clinical | val | ragbench_pubmedqa | 526 | 958.6 | 917.8 | 1.52 |
| clinical | val | all sources | 2352 | 752.8 | 755.0 | 0.34 |
| clinical | test | medhallu | 1998 | 548.1 | 520.0 | 0.00 |
| clinical | test | ragbench_covidqa | 105 | 821.5 | 742.8 | 0.00 |
| clinical | test | ragbench_pubmedqa | 522 | 942.5 | 902.0 | 0.77 |
| clinical | test | all sources | 2625 | 733.1 | 732.8 | 0.15 |
| clinical | test_full | medhallu | 2000 | 548.1 | 520.0 | 0.00 |
| clinical | test_full | ragbench_covidqa | 246 | 839.5 | 744.0 | 0.00 |
| clinical | test_full | ragbench_pubmedqa | 2450 | 913.1 | 871.5 | 0.82 |
| clinical | test_full | all sources | 4696 | 845.7 | 808.2 | 0.43 |

## Provenance

- tokenizer: answerdotai/ModernBERT-base
- tokenizer_revision: 8949b909ec900327062f0ebf497f51aef5e6f0c8
- n_special: 3
- self_check_rows: 1400 (full length == Collator.encode_with_response_budget at an untruncating window)
- sha1 data/unified_v2/train.jsonl: c2bbbc86984b2b04940d10bc3f43e9f845b49304
- sha1 data/unified_v2/val.jsonl: 7097a7b6316e42460672df9ded06a3372311a8da
- sha1 data/unified_v2/test.jsonl: 058075f8fb65d233a5c5883a7f72eb73eb7bd966
- sha1 data/clinical/train.jsonl.gz: 9c1cb0327fac279fd2515b8d288eb371e4558ea6
- sha1 data/clinical/val.jsonl: 92fe32ae2a2dc75117fb8839b8b6027f71e41f32
- sha1 data/clinical/test.jsonl: c6778ff2aa704499d6e38f4c8060605621078689
- sha1 data/clinical/test_full.jsonl: 154f307ca8a9c7b9d8009d9233e9f4de5909d02e
- git_sha: 72f300b
- git_dirty: False
- command: python -m scripts.analysis.input_lengths 
