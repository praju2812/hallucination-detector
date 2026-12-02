# Kaggle notebooks

The notebooks used for the reported runs (outputs cleared), copied unchanged except that outputs and execution
counts are cleared and `latency_t4.ipynb` has its pinned commit filled in (see below). Each clones this repository, checks out its pinned commit, installs `requirements.txt` and writes under
`/kaggle/working/`. All need Internet on; the latency notebook also needs one Kaggle input.

| Notebook | Produces | Pinned commit | Kaggle inputs | Accelerator |
|---|---|---|---|---|
| `train_G.ipynb` | G runs, seeds 42, 43, 44 (`runs/run_seed*/`) and `logs/wall_times.json` | `266b0b3c04b03836d7c0f835d183c624e2d763d3` | none | GPU T4 |
| `train_C.ipynb` | C smoke run, then C runs, seeds 42, 43, 44, and `logs/wall_times_C.json` | `525c33c8f280b83ff8ad8682804b86a100f938a5` | none | GPU T4 |
| `train_GC.ipynb` | G+C smoke run, then G+C runs, seeds 42, 43, 44, and `logs/wall_times_GC.json` | `525c33c8f280b83ff8ad8682804b86a100f938a5` | none | GPU T4 |
| `score_nli.ipynb` | zero-shot NLI scores (`results/nli/<model>/predictions.jsonl`, `scoring.json`) after a 100-row smoke run | `f63ebec57a45adc815b20f6d84ba35935ec517c0` | none | GPU T4 |
| `latency_t4.ipynb` | G (seed 43) and NLI latency and cost (`results/latency/{g,nli}_t4.json` and `_requests.jsonl`) | `61ecd6ebc2f134a1173d399f4c5d2d978304044e` (see below) | output of the `train_G` notebook (`runs/run_seed43_20261121_000845/best.pt`) | GPU T4 |

`latency_t4.ipynb`: the saved copy predates pasting the SHA, so its `PINNED_SHA` held a placeholder. It is set
here to `61ecd6ebc2f134a1173d399f4c5d2d978304044e`, the value used in the reported Kaggle run (whose output and
`results/latency/g_t4.json` record `61ecd6e`). This is the only change to any cell.

Settings live in each notebook's first code cell (`CONFIG`). Downloaded outputs go into the repository root
(`runs/`, `results/`), as described in the last cell of each notebook.
