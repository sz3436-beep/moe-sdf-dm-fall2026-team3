# Main experiment: Thingi10K, 20 test shapes x 2 seeds (Colab T4, 2026-12-12/13)

Final configuration from tuning (results/tuning/summary.md): K=256, 5000 steps, lr 2e-3 (cosine),
FPS anchors, spacing-based per-expert sigma_j, per-expert Gaussian modulation; MLP baselines
use the same data, loss, steps and lr. The 3 tuning shapes (777037, 472118, 762975) are excluded.
Raw CSV: MyDrive/moe-sdf-work/results/main/results.csv; produced by colab_drive_run.ipynb.
Paired statistics: `python -m experiments.analyze_main --csv results/main/results.csv`.

## Averages (mean ± std over 20 shapes x 2 seeds)

| model | params | CD-L1 x1e3 ↓ | F@0.01 ↑ | IoU ↑ | NC ↑ | MAE-near x1e3 ↓ | latency ms (4096 pts) ↓ | train s / run |
|---|---|---|---|---|---|---|---|---|
| MoE (K=256) | 55.7k | **4.98 ± 1.5** | **0.934 ± 0.09** | **0.967 ± 0.03** | **0.959 ± 0.03** | 1.29 ± 0.57 | 24.7 | ~416 |
| MLP, parameter-matched | 55.3k | 5.11 ± 1.6 | 0.928 ± 0.09 | 0.964 ± 0.04 | 0.955 ± 0.04 | 1.22 ± 0.66 | **0.65** | ~36 |
| MLP, compute-matched | 1.43M | 5.59 ± 2.7 | 0.910 ± 0.13 | 0.966 ± 0.06 | 0.941 ± 0.08 | **1.01 ± 1.6** | 5.9 | ~101 |

Part (c), first 5 test shapes, seed 0:

| model | CD-L1 x1e3 | F@0.01 | IoU | latency ms |
|---|---|---|---|---|
| shared-basis MoE, exact attention | 5.64 | 0.925 | 0.954 | 1.04 |
| same weights, cached linear attention m=64 / 128 / 512 | 214 / 224 / 191 | 0.06 / 0.04 / 0.04 | 0.05 / 0.06 / 0.07 | 0.97 / 1.12 / 1.23 |

## Paired comparison (per-shape means over seeds, 20 shapes)

MoE vs parameter-matched MLP

| metric | MoE | MLP | median diff (MoE - MLP) | MoE wins / ties (<1%) / losses | Wilcoxon p |
|---|---|---|---|---|---|
| CD-L1 x1e3 | 4.976 | 5.114 | +0.022 | 5 / 7 / 8 | 0.52 |
| F@0.01 | 0.934 | 0.928 | -0.001 | 4 / 13 / 3 | 0.48 |
| IoU | 0.967 | 0.964 | -0.001 | 4 / 13 / 3 | 0.62 |
| NC | 0.959 | 0.955 | -0.001 | 3 / 15 / 2 | 0.39 |
| MAE-near x1e3 | 1.285 | 1.222 | +0.081 | 7 / 0 / 13 | 0.13 |

MoE vs compute-matched MLP

| metric | MoE | MLP | median diff | wins / ties / losses | Wilcoxon p |
|---|---|---|---|---|---|
| CD-L1 x1e3 | 4.976 | 5.593 | +0.119 | 5 / 2 / 13 | 0.23 |
| F@0.01 | 0.934 | 0.910 | -0.003 | 4 / 10 / 6 | 0.35 |
| IoU | 0.967 | 0.966 | -0.007 | 3 / 9 / 8 | 0.07 |
| NC | 0.959 | 0.941 | -0.003 | 3 / 13 / 4 | 0.26 |
| MAE-near x1e3 | 1.285 | 1.014 | +0.485 | 1 / 0 / 19 | 0.001 |

Seed variability (mean per-shape std across the 2 seeds): CD-L1 x1e3 MoE 0.023, MLP-param 0.071,
MLP-compute 0.146; F@0.01 MoE 0.0014, MLP-param 0.0027, MLP-compute 0.0040.

Per-shape F@0.01 (mean over seeds)

| shape | MoE | MLP-param | MLP-compute |
|---|---|---|---|
| 1044252 | 0.998 | 0.998 | 0.999 |
| 105413 | 0.817 | 0.821 | 0.826 |
| 118679 | 0.625 | 0.626 | 0.635 |
| 125066 | 0.909 | 0.921 | 0.931 |
| 129973 | 0.984 | 0.985 | 0.990 |
| 248192 | 0.772 | 0.773 | 0.773 |
| 280654 | 0.880 | 0.889 | 0.908 |
| 49380 | 1.000 | 1.000 | 1.000 |
| 509319 | 0.945 | 0.953 | 0.949 |
| 548871 | 0.964 | 0.986 | 0.991 |
| 65618 | 0.999 | 0.999 | 0.999 |
| 71712 | 0.981 | 0.956 | 0.924 |
| 72670 | 0.928 | 0.933 | 0.957 |
| 736023 | 0.961 | 0.931 | 0.859 |
| 741532 | 0.959 | 0.951 | 0.516 |
| 76057 | 0.993 | 0.983 | 0.988 |
| 762596 | 0.989 | 0.991 | 0.992 |
| 789078 | 0.990 | 0.994 | 0.998 |
| 87825 | 0.995 | 0.996 | 0.999 |
| 925244 | 0.982 | 0.870 | 0.966 |

## Findings

1. Accuracy: MoE and the parameter-matched MLP are statistically indistinguishable (all Wilcoxon
   p > 0.1; most shapes within 1%). MoE's better *means* come from a few shapes where the MLP
   failed (925244, 736023), while the *medians* slightly favour the MLP.
2. Robustness: MoE has no failure cases and 2-3x lower seed variance; the MLPs occasionally
   converge to a poor solution (MLP-compute on 741532: F 0.52 with both seeds; on 736023: 0.86;
   MLP-param on 925244: 0.87). The local first-order experts seem to act as a stabilising prior.
3. The compute-matched MLP (26x more parameters) has the lowest near-surface SDF error
   (better in 19/20 shapes, p=0.001) but the worst mean Chamfer/F-score because of those failures.
4. Cost: MoE is ~38x slower to query than the parameter-matched MLP and ~4x slower than the
   compute-matched one, and ~11x slower to train, because every query evaluates all K experts.
5. Part (c): exact shared-basis attention is close to MoE (F 0.925), but the cached random-feature
   approximation collapses (IoU ~0.06) at every m, consistent with the tuning finding that the
   model needs sharp attention (small sigma), where positive random features have huge variance.
