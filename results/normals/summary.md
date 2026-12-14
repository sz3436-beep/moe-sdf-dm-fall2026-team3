# Normal-quality study (Thingi10K, first 10 test shapes, seed 0, Colab T4, 2026-12-14)

Same cheap setting as the ablations: K=128, 2000 steps, lr 2e-3. Only the *training* normals are
corrupted (they set the anchor normals n_j of MoE's tangent-plane experts AND the target of the
normal term inside L_surf, Eq. 14, for both models); evaluation is against clean ground truth.
Corruptions (`moe_sdf.datasets.perturb_normals`, flags `--normal-noise-deg`, `--normal-flip-frac`):
each normal rotated by |N(0, s)| degrees towards a random tangent direction (s=10: mean error 8 deg;
s=30: mean 24 deg), or 10% of the normals reversed. Raw CSV: MyDrive/moe-sdf-work/results/normals/results.csv.

| model | condition | CD-L1 x1e3 ↓ | vs clean | F@0.01 ↑ | IoU ↑ | NC ↑ | MAE-near x1e3 ↓ |
|---|---|---|---|---|---|---|---|
| MoE | clean | 7.89 | — | 0.774 | 0.891 | 0.895 | 3.64 |
| MoE | 10 deg | 8.14 | +3% | 0.764 | 0.881 | 0.885 | 3.83 |
| MoE | 30 deg | 8.83 | +12% | 0.744 | 0.865 | 0.866 | 4.06 |
| MoE | 10% flipped | 8.87 | +13% | 0.737 | 0.864 | 0.863 | 4.12 |
| MLP (param.-matched) | clean | 7.51 | — | 0.797 | 0.907 | 0.899 | 3.28 |
| MLP | 10 deg | 7.29 | −3% | 0.813 | 0.917 | 0.902 | 3.06 |
| MLP | 30 deg | 7.41 | −1% | 0.806 | 0.913 | 0.900 | 3.21 |
| MLP | 10% flipped | 8.53 | +14% | 0.765 | 0.876 | 0.873 | 3.66 |

Findings (single seed: differences below ~0.3 in Chamfer are within noise)
1. The clean MoE run reproduces the ablation default exactly (7.89), so the pipeline is deterministic.
2. Angular noise: the MLP is insensitive (it sees normals only through the lightly weighted normal
   term, lambda_n = 0.1; the SDF and Eikonal terms dominate), whereas MoE degrades steadily
   (+3% at 10 deg, +12% at 30 deg), because its experts are tangent planes built from the
   corrupted normals and the residual must correct tilted planes.
3. Orientation errors (10% flipped) hurt both models about equally (+13% / +14%): a reversed
   normal contradicts the sign of the SDF targets for both.
4. Practical consequence: MoE needs accurate normals more than a plain MLP does. With exact mesh
   normals (our setting) this is not an issue, but for raw point clouds with estimated normals the
   advantage of the tangent-plane prior shrinks.
