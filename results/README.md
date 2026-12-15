# Results

Each folder holds the results behind one part of the report. `results.csv` has one row per
run (shape x model variant x K x seed) with every metric; `summary.md` is the table printed
from it; `run_config.json` is the command-line configuration of the last run written to that
folder. Summaries and paired tests can be regenerated with
`python -m experiments.main_comparison --stage summary --out results/<folder>` and
`python -m experiments.analyze_main --csv results/<folder>/results.csv`.

| Folder | Report |
|---|---|
| `anchor_selection/`, `anchor_selection_mu075/`, `anchor_selection_k1024/` | Table 4 and Sec. 3.6 (synthetic shapes) |
| `linear_attention/torus_pilot.csv` | torus pilot table, Sec. 3.7 |
| `thingi_pilot/` | first pilot run on Thingi10K, before tuning |
| `tuning/` | hyper-parameter tuning on the 3 Thingi10K development shapes (Sec. 4) |
| `main/` | Thingi10K main comparison and linear-attention evaluation (Tables 5, 6, 8) |
| `main_shapenet_v3/` | ShapeNet main comparison, paired tests and linear-attention evaluation (Tables 5, 6, 8) |
| `ksweep/` | Fig. 1 |
| `ablations/` | Table 7, including the three-seed anchor and width ablations |
| `normals/` | noisy-normals study (Sec. 5) |

## Anchor selection (Sec. 3.6)

Produced by `experiments/anchor_selection.py`.

- `anchor_selection/geometry.csv`: training-free metrics, 3 shapes x 5 methods x K in {64, 256, 1024} x 3 seeds, mu = 0.25 for the curvature methods.
- `anchor_selection_mu075/geometry.csv`: the same for the two curvature methods with mu = 0.75 (the value used in the report and in training).
- `anchor_selection/train.csv`: trained-model SDF error, 3 shapes x 5 methods x K in {64, 256}, seed 0, 1000 steps, mu = 0.75.

Reproduce the summary tables: `python -m experiments.anchor_selection --stage summary`.
- `anchor_selection/sigma_ablation.csv`: FPS, K = 256, seed 0, 1000 steps, with a constant initial width sigma_j = 0.1. The matching nearest-anchor runs are the `fps`, K = 256 rows of `train.csv`.
