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
