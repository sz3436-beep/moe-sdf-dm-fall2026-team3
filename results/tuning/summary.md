# Hyper-parameter tuning on development shapes (Colab T4, 2026-12-12)

Development shapes (excluded from the final evaluation): 777037, 472118, 762975 (Thingi10K).
Base: K=128, 2000 steps, lr 1e-3 (cosine), sigma_j from anchor spacing (Eq. 19), seed 0.
One factor changed at a time; the parameter-matched MLP gets the same lr / steps options.
Raw results: MyDrive/moe-sdf-work/results/tuning/results.csv (Colab), produced by `python -m experiments.tune`.

| config | CD-L1 x1e3 ↓ | F@0.01 ↑ | IoU ↑ | NC ↑ | MAE-near x1e3 ↓ | latency ms | params |
|---|---|---|---|---|---|---|---|
| MoE base (K=128) | 5.81 | 0.850 | 0.896 | 0.939 | 2.61 | 12.8 | 49.4k |
| MoE K=256 | 5.53 | 0.877 | 0.924 | 0.942 | 2.10 | 25.2 | 55.7k |
| MoE K=512 | **5.13** | **0.889** | 0.935 | 0.951 | 1.77 | 50.0 | 68.3k |
| MoE 5000 steps | 5.16 | 0.887 | **0.950** | **0.952** | **1.66** | 12.7 | 49.4k |
| MoE sigma x2 | 7.69 | 0.768 | 0.794 | 0.904 | 3.80 | 12.7 | 49.4k |
| MoE sigma x4 | 7.82 | 0.758 | 0.788 | 0.894 | 3.64 | 12.8 | 49.4k |
| MoE lr 5e-4 | 6.69 | 0.802 | 0.858 | 0.925 | 3.69 | 12.8 | 49.4k |
| MoE lr 2e-3 | 5.37 | 0.876 | 0.932 | 0.948 | 1.85 | 12.8 | 49.4k |
| MLP base | 5.43 | 0.869 | 0.910 | 0.945 | 2.03 | 0.74 | 49.2k |
| MLP 5000 steps | **4.81** | **0.900** | **0.970** | **0.961** | **0.99** | 0.80 | 49.2k |
| MLP lr 5e-4 | 6.67 | 0.810 | 0.834 | 0.913 | 3.12 | 0.61 | 49.2k |
| MLP lr 2e-3 | 5.14 | 0.883 | 0.943 | 0.951 | 1.51 | 0.62 | 49.2k |

Findings
- Both models are under-trained at 2000 steps: 5000 steps and lr 2e-3 help both.
- More experts help MoE (K=128 -> 512), at linear cost in query time.
- Wider Gaussians (sigma x2, x4) clearly hurt: the exact model needs sharp, local attention.
  This is the regime where Part (c)'s random-feature approximation fails, so enlarging sigma
  is not a way to rescue the linear-attention variant.
- With each side's best single change, the MLP (4.81 / 0.900) is still ahead of MoE (5.13 / 0.889).

## Confirmation of the combined configuration (5000 steps + lr 2e-3)

| config | CD-L1 x1e3 ↓ | F@0.01 ↑ | IoU ↑ | NC ↑ | MAE-near x1e3 ↓ | latency ms | params | train s / shape |
|---|---|---|---|---|---|---|---|---|
| MoE K=256, 5000 steps, lr 2e-3 | 4.86 | 0.900 | 0.967 | 0.959 | 1.06 | 25.2 | 55.7k | ~430 |
| MLP (param-matched to K=256), 5000 steps, lr 2e-3 | **4.73** | **0.903** | **0.979** | **0.963** | **0.69** | 0.77 | 55.3k | ~42 |

The combination improves both models over every single-factor change; it is the final
configuration for the main experiment. The remaining gap (MLP slightly ahead) is now small.
