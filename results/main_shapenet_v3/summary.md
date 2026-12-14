# Main experiment: ShapeNet v2, 20 test shapes x 2 seeds (Colab T4, 2026-12-13/14)

Same final configuration as Thingi10K (results/main/summary.md): K=256, 5000 steps, lr 2e-3 (cosine),
FPS anchors, spacing-based sigma_j, per-expert Gaussian modulation; MLP baselines share data, loss, steps, lr.
Raw CSV: MyDrive/moe-sdf-work/results/main_shapenet_v3/results.csv; produced by the "ShapeNet" cell of
colab_drive_run.ipynb. Paired statistics: `python -m experiments.analyze_main --csv results/main_shapenet_v3/results.csv`.

## Data and watertight preprocessing

- 5 categories (airplane 02691156, chair 03001627, lamp 03636649, sofa 04256520, table 04379243), 4 shapes each.
- Raw ShapeNet meshes are not watertight (open boundaries, interior faces, inconsistent orientation), so the
  inside/outside label is ill-defined. Following DeepSDF / Occupancy Networks practice, each mesh is replaced by a
  **watertight proxy**: marching cubes of the |generalized winding number| at level 0.5 on a 192^3 grid in [-1,1]^3
  (`datasets.make_watertight`, `prepare_data --watertight-res 192`). Ground-truth SDF, surface samples and metrics
  are all computed against the proxy.
- 23 meshes tried, 20 kept (4 per category); rejected meshes failed the sign check (>= 0.95 agreement)
  or had an empty interior. Sign checks of kept shapes: 0.956 - 1.000.
- Earlier attempts (results/main_shapenet, results/main_shapenet_v2) used the raw meshes; they are invalid
  (IoU ~ 0 on inverted meshes; only 14/60 shapes passed the sign check) and are not reported.

## Averages (mean ± std over 20 shapes x 2 seeds)

| model | params | CD-L1 x1e3 ↓ | F@0.01 ↑ | IoU ↑ | NC ↑ | MAE-near x1e3 ↓ | latency ms (4096 pts) ↓ |
|---|---|---|---|---|---|---|---|
| MoE (K=256) | 55.7k | **4.89 ± 1.3** | 0.939 ± 0.065 | 0.940 ± 0.092 | **0.914 ± 0.067** | 1.72 ± 0.94 | 25.0 |
| MLP, parameter-matched | 55.3k | 4.94 ± 1.5 | 0.937 ± 0.079 | 0.937 ± 0.12 | 0.910 ± 0.089 | 1.56 ± 1.0 | **0.65** |
| MLP, compute-matched | 1.43M | 4.92 ± 1.6 | **0.941 ± 0.080** | **0.949 ± 0.13** | 0.914 ± 0.093 | **1.13 ± 1.1** | 6.3 |

Part (c), first 5 test shapes, seed 0:

| model | CD-L1 x1e3 | F@0.01 | IoU | latency ms |
|---|---|---|---|---|
| shared-basis MoE, exact attention | 6.45 | 0.858 | 0.865 | 1.34 |
| same weights, cached linear attention m=64 / 128 / 512 | 223 / 182 / 213 | 0.035 / 0.047 / 0.048 | 0.15 / 0.14 / 0.12 | 1.01 / 1.08 / 1.41 |

## Paired comparison (per-shape means over seeds, 20 shapes; "wins" = MoE better, ties = within 1%)

MoE vs parameter-matched MLP

| metric | MoE | MLP | median diff (MoE - MLP) | wins / ties / losses | Wilcoxon p |
|---|---|---|---|---|---|
| CD-L1 x1e3 | 4.890 | 4.938 | +0.040 | 3 / 8 / 9 | 0.083 |
| F@0.01 | 0.939 | 0.937 | -0.001 | 2 / 15 / 3 | 0.027 |
| IoU | 0.940 | 0.937 | -0.001 | 1 / 15 / 4 | 0.019 |
| NC | 0.914 | 0.910 | -0.002 | 2 / 15 / 3 | 0.070 |
| MAE-near x1e3 | 1.717 | 1.558 | +0.137 | 6 / 1 / 13 | 0.019 |

MoE vs compute-matched MLP

| metric | MoE | MLP | median diff | wins / ties / losses | Wilcoxon p |
|---|---|---|---|---|---|
| CD-L1 x1e3 | 4.890 | 4.919 | +0.134 | 2 / 3 / 15 | 0.014 |
| F@0.01 | 0.939 | 0.941 | -0.004 | 2 / 11 / 7 | 0.024 |
| IoU | 0.940 | 0.949 | -0.009 | 1 / 10 / 9 | 0.001 |
| NC | 0.914 | 0.914 | -0.004 | 1 / 14 / 5 | 0.001 |
| MAE-near x1e3 | 1.717 | 1.130 | +0.452 | 1 / 0 / 19 | <0.001 |

Seed variability (mean per-shape std across seeds): CD-L1 x1e3 — MoE 0.057, MLP-param 0.037, MLP-compute 0.045;
F@0.01 — 0.0030 / 0.0021 / 0.0013.

## Per-shape F@0.01 (mean over seeds)

| shape | MoE | MLP-param | MLP-compute |
|---|---|---|---|
| airplane 24c4991 | 0.967 | 0.957 | 0.960 |
| airplane 45a4b43 | 0.943 | 0.955 | 0.957 |
| airplane a87c4be | 0.937 | 0.946 | 0.957 |
| airplane d5f01e2 | 0.972 | 0.981 | 0.981 |
| chair 4566839 | 0.972 | 0.975 | 0.971 |
| chair 606bd97 | 0.962 | 0.963 | 0.966 |
| chair 7ec2388 | 0.878 | 0.879 | 0.883 |
| chair d3a958a | 0.996 | 0.997 | 0.998 |
| lamp 1ac102f | 0.966 | 0.960 | 0.955 |
| lamp 97c26d6 | 0.827 | 0.838 | 0.903 |
| lamp e333f7f | **0.795** | 0.687 | 0.662 |
| lamp e444085 | 0.998 | 0.999 | 1.000 |
| sofa 1575354 | 0.994 | 0.995 | 0.995 |
| sofa 16a5920 | 0.945 | 0.950 | 0.958 |
| sofa 918ae8a | 0.777 | 0.779 | 0.788 |
| sofa b08fb5e | 0.956 | 0.963 | 0.969 |
| table 3b9e28a | 0.961 | 0.968 | 0.969 |
| table 51fd921 | 0.954 | 0.965 | 0.972 |
| table 77e24ba | 0.991 | 0.992 | 0.994 |
| table 91c3c63 | 0.990 | 0.991 | 0.993 |

## Findings (and comparison with Thingi10K)

1. **All three models are within ~1% of each other on ShapeNet**, as on Thingi10K. MoE has the lowest mean
   Chamfer (4.89 vs 4.94 / 4.92), but this mean is carried by one hard thin lamp (e333f7f, F 0.795 vs 0.687 / 0.662).
   On the typical shape MoE is marginally *behind*: per-shape medians favour the MLPs, and the tiny differences
   are consistent enough to be significant (vs MLP-param: F p=0.027, IoU p=0.019; vs MLP-compute: CD p=0.014,
   IoU p=0.001). On Thingi10K the same comparison vs MLP-param was not significant (all p > 0.1) with MoE ahead
   in the mean. Honest summary: **MoE is on par with a parameter-matched MLP, not better**, and slightly behind
   a 25x larger MLP on ShapeNet.
2. **Near-surface SDF accuracy is MoE's weak point on both datasets** (MAE-near: MoE worst on ShapeNet,
   loses to MLP-compute on 19/20 shapes). The tangent-plane experts get the zero level set right but the
   field away from it is less accurate than a smooth global MLP.
3. **Robustness on hard shapes.** The largest per-shape gap is in MoE's favour (lamp e333f7f, +0.11 F), echoing
   Thingi10K where MoE had no failures. However, the seed-variance advantage seen on Thingi10K (2-3x lower)
   does not reproduce: on ShapeNet MoE has the highest seed variance (still small: 0.003 F).
4. **Cost.** MoE is ~39x slower to query than the parameter-matched MLP and ~4x slower than the compute-matched
   one (25 ms vs 0.65 / 6.3 ms for 4096 points), and ~12x slower to train (~420 s vs ~36 s).
5. **Part (c).** Exact shared-basis attention is competitive (CD 6.45) and fast (1.3 ms), but the cached
   random-feature path fails exactly as on Thingi10K (IoU ~0.12-0.15 for every m): with spacing-based sigma at K=256
   the attention is too sharp for positive random features. This is a property of the approximation, not of the data.
6. ShapeNet is harder than Thingi10K for all models (IoU ~0.94 vs ~0.965; NC ~0.91 vs ~0.955), driven by thin
   structures (lamps, sofa 918ae8a, chair 7ec2388) where the 192^3 watertight proxy and 0.01 F-threshold are tight.
