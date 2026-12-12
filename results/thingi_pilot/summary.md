# Thingi10K pilot (Colab T4, 2026-12-12)

Setup: 5 Thingi10K shapes (280654, 741532, 129973, 72670, 71712), seed 0, K=128, 2000 steps,
batch 2048, marching cubes 128^3. Default MoE (FPS anchors, spacing-based sigma_j, per-expert
Gaussian modulation). Preprocessing: 40/40 shapes ok (winding-number sign, sign check 1.0).

| variant | params | CD-L1 x1e3 | F@0.01 | IoU | NC | MAE-near x1e3 | latency ms (4096 pts) | train s |
|---|---|---|---|---|---|---|---|---|
| mlp_compute | 734k | 7.52 ± 3.0 | 0.828 ± 0.16 | 0.922 ± 0.04 | 0.862 | 3.21 ± 2.5 | 2.91 | 27 |
| mlp_param | 49.2k | 8.24 ± 2.7 | 0.774 ± 0.14 | 0.888 ± 0.03 | 0.849 | 4.54 ± 2.0 | 0.71 | 15 |
| moe | 49.4k | 10.45 ± 2.6 | 0.694 ± 0.14 | 0.826 ± 0.08 | 0.813 | 5.71 ± 2.1 | 12.29 | 86 |

Per shape, MoE is behind the parameter-matched MLP on 5/5 shapes in Chamfer and F-score
(tie on 741532).
