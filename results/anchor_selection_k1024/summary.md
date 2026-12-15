# Anchor-selection training at K=1024

Same protocol as the K=64/256 runs in results/anchor_selection/train.csv: torus, box, cylinder; 1000 Adam steps, batch 2048, seed 0, mu=0.75; Colab T4 (~330 s per run). Cylinder kmeans and curvature_fps were rerun on a fresh runtime after a disconnect.

Near-surface SDF error (|sdf|<0.05) x1e-3, mean over the 3 shapes:

| method | K=64 | K=256 | K=1024 | torus | box | cylinder (K=1024) |
|---|---|---|---|---|---|---|
| Uniform random | 0.386 | 0.311 | 0.278 | 0.181 | 0.372 | 0.280 |
| FPS | 0.325 | 0.186 | 0.227 | 0.049 | 0.435 | 0.197 |
| Curvature-weighted | 0.425 | 0.326 | 0.291 | 0.185 | 0.409 | 0.278 |
| K-means centers | 0.357 | 0.191 | 0.243 | 0.044 | 0.514 | 0.170 |
| Curvature-adaptive FPS | 0.421 | 0.203 | 0.211 | 0.045 | 0.407 | 0.180 |
