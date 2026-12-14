# Ablations (Table 5) — Thingi10K, first 10 test shapes, seed 0

Cheaper setting than the main experiment: K=128, 2000 steps, lr 2e-3 (so absolute numbers are
worse than in results/main). Each row changes one switch of Table 2 relative to the default MoE
(shared residual, free keys, learned tau, per-expert Gaussian modulation with renormalisation,
FPS anchors, sigma_j from anchor spacing, full loss). Raw CSV:
MyDrive/moe-sdf-work/results/ablations/results.csv. Single seed: differences below ~0.3 in
Chamfer x1e3 are within run-to-run noise.

| variant (one change) | CD-L1 x1e3 ↓ | F@0.01 ↑ | IoU ↑ | NC ↑ | MAE-near x1e3 ↓ | latency ms | params |
|---|---|---|---|---|---|---|---|
| **default MoE** | 7.89 | 0.774 | 0.891 | 0.895 | 3.64 | 12.3 | 49.4k |
| modulation: none | 12.76 | 0.653 | 0.766 | 0.815 | 5.86 | 12.1 | 49.3k |
| modulation: shared Gaussian | 7.68 | 0.785 | 0.894 | 0.899 | 3.51 | 12.3 | 49.3k |
| modulation: polynomial | 7.82 | 0.778 | 0.891 | 0.895 | 3.57 | 12.6 | 49.3k |
| modulation: free-form | 12.03 | 0.675 | 0.781 | 0.822 | 5.29 | 16.8 | 50.5k |
| modulation without renormalisation | 8.94 | 0.726 | 0.859 | 0.869 | 4.83 | 12.3 | 49.3k |
| independent experts (no shared residual) | **6.13** | **0.878** | **0.949** | **0.945** | **2.05** | 9.5 | 616k |
| tied keys | 8.67 | 0.754 | 0.866 | 0.876 | 3.88 | 12.4 | 68.6k |
| fixed tau | 8.00 | 0.766 | 0.886 | 0.890 | 3.77 | 12.3 | 49.4k |
| constant sigma (0.1) instead of spacing-based | 6.95 | 0.830 | 0.929 | 0.918 | 3.00 | 12.3 | 49.4k |
| anchors: uniform random | 7.81 | 0.774 | 0.895 | 0.894 | 3.62 | 12.3 | 49.4k |
| anchors: k-means | 8.35 | 0.755 | 0.880 | 0.877 | 3.93 | 12.3 | 49.4k |
| anchors: curvature-adaptive FPS | 8.37 | 0.758 | 0.871 | 0.881 | 3.97 | 12.3 | 49.4k |
| no Eikonal loss | 8.17 | 0.762 | 0.881 | 0.882 | 3.76 | 12.2 | 49.4k |
| no surface loss | 11.85 | 0.662 | 0.792 | 0.817 | 7.04 | 12.2 | 49.4k |

Findings
1. Distance modulation is essential: without it (or with an unconstrained free-form g) the
   error rises by 50-60%. Its exact form does not matter (Gaussian per-expert/shared, polynomial all
   within noise), but renormalising after modulation does (+13% error without it).
2. Independent per-expert residual networks are much more accurate (-22% Chamfer) but use 12x the
   parameters; the shared residual is what makes MoE parameter-competitive.
3. A constant, small sigma (0.1) beats the spacing-based initialisation of Part (b) (-12% Chamfer),
   consistent with the tuning result that wider Gaussians hurt: Eq. 19 gives too-wide experts here.
4. Anchor selection matters little on these meshes: uniform ≈ FPS; k-means and curvature-adaptive
   FPS are slightly worse. This does not reproduce Part (b)'s synthetic-shape advantage of FPS.
5. The surface loss is essential (+50% error without it); the Eikonal term and a learned tau help a
   little; tied keys hurt.

## Three seeds for the anchor / sigma variants (added 2026-12-14)

Same setting (K=128, 2000 steps, lr 2e-3, first 10 Thingi10K test shapes); seeds 0, 1, 2 for the default
MoE (FPS anchors, spacing-based sigma_j) and the four variants it is compared with. Paired two-sided
Wilcoxon signed-rank test on per-shape means over the 3 seeds (10 shapes); "W/T/L" = shapes where the
variant is better / within 1% / worse than the default.

| variant | CD-L1 x1e3 | F@0.01 | IoU | MAE-near x1e3 | W/T/L (CD) | p (CD) | p (IoU) |
|---|---|---|---|---|---|---|---|
| default (FPS, spacing sigma) | 7.89 | 0.773 | 0.891 | 3.65 | — | — | — |
| constant sigma = 0.1 | **6.89** | **0.832** | **0.930** | **2.97** | 8 / 1 / 1 | **0.010** | **0.014** |
| uniform anchors | 7.91 | 0.772 | 0.892 | 3.73 | 3 / 4 / 3 | 1.00 | 0.85 |
| k-means anchors | 8.21 | 0.761 | 0.884 | 3.82 | 4 / 3 / 3 | 0.63 | 0.77 |
| curvature-adaptive FPS | 8.19 | 0.763 | 0.877 | 3.91 | 1 / 1 / 8 | 0.064 | **0.014** |

Seed variability (mean per-shape std over seeds, CD-L1 x1e3): default 0.23, uniform 0.25, k-means 0.16,
curvature-adaptive FPS 0.32, constant sigma 0.13 — so the earlier "~0.3 is within noise" estimate was right.

Findings
1. Constant sigma = 0.1 is significantly better than the spacing-based initialization (-13% Chamfer,
   better on 8/10 shapes, p = 0.010; all five metrics p <= 0.014). This is robust.
2. Uniform random anchors are indistinguishable from FPS (p = 1.0).
3. k-means is not significantly worse (p = 0.63); its higher mean comes mostly from one shape (509319).
4. Curvature-adaptive FPS is worse than FPS on 8/10 shapes; significant for IoU (p = 0.014), borderline
   for Chamfer (p = 0.064).
