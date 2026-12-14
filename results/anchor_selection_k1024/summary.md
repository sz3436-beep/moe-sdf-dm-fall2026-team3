# Anchor-selection training at K=1024

Same protocol as the K=64/256 runs in results/anchor_selection/train.csv: torus, box, cylinder; 1000 Adam steps, batch 2048, seed 0, mu=0.75; Colab T4 (~330 s per run). Cylinder kmeans and curvature_fps were rerun on a fresh runtime after a disconnect.

Near-surface SDF error (|sdf|<0.05) x1e-3, mean over the 3 shapes:

| method | K=64 | K=256 | K=1024 | torus | box | cylinder (K=1024) |
|---|---|---|---|---|---|---|
| Uniform random | 0.386 | 0.311 | 0.277 | 0.180 | 0.370 | 0.280 |
| FPS | 0.325 | 0.186 | 0.227 | 0.050 | 0.430 | 0.200 |
| Curvature-weighted | 0.425 | 0.326 | 0.293 | 0.190 | 0.410 | 0.280 |
| K-means centers | 0.357 | 0.191 | 0.240 | 0.040 | 0.510 | 0.170 |
| Curvature-adaptive FPS | 0.421 | 0.203 | 0.213 | 0.050 | 0.410 | 0.180 |
