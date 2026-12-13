# K sweep (Thingi10K, first 10 test shapes, seed 0, 5000 steps, lr 2e-3)

MoE and the parameter-matched MLP at K=128 and K=512 (the MLP is matched to the MoE's parameter
count at each K). K=256 for the same shapes is part of results/main (20 shapes x 2 seeds).
Raw CSV: MyDrive/moe-sdf-work/results/ksweep/results.csv.

| model | K | params | CD-L1 x1e3 ↓ | F@0.01 ↑ | IoU ↑ | NC ↑ | MAE-near x1e3 ↓ | latency ms ↓ |
|---|---|---|---|---|---|---|---|---|
| MoE | 128 | 49.4k | 6.03 ± 1.4 | 0.883 ± 0.10 | 0.949 ± 0.04 | 0.947 | 1.91 | 12.2 |
| MLP (param-matched) | 128 | 49.2k | 6.03 ± 1.5 | 0.888 ± 0.11 | 0.962 ± 0.02 | 0.944 | 1.61 | 0.70 |
| MoE | 512 | 68.3k | **5.60 ± 1.4** | **0.910 ± 0.11** | **0.969 ± 0.02** | **0.958** | **1.32** | 48.5 |
| MLP (param-matched) | 512 | 68.4k | 6.18 ± 1.7 | 0.879 ± 0.11 | 0.959 ± 0.03 | 0.936 | 1.55 | 0.63 |

Findings
- At K=128 MoE and MLP are tied; at K=512 MoE is better on every metric (Chamfer -9%, F +0.03),
  whereas making the MLP bigger (49k -> 68k parameters) does not help it.
- The price is linear in K: query latency 12 ms (K=128) -> 25 ms (K=256) -> 49 ms (K=512)
  versus ~0.7 ms for the MLP; MoE accuracy keeps improving with K, the MLP's does not with width.
