"""Part (d): small hyper-parameter study on held-out *development* shapes.

The tuning shapes are never used in the final evaluation (run main_comparison with
--exclude-ids <the same ids>). One factor is changed at a time around the base setting
(K=128, 2000 steps, lr 1e-3, sigma_j from the anchor spacing), and the MLP baseline gets the
same budget for the factors it shares (learning rate, steps), so both sides are tuned equally.

Example (Colab, T4, about 1 hour for 3 shapes):
    python -m experiments.tune --data data/thingi10k --out results/tuning
    python -m experiments.main_comparison --stage summary --out results/tuning
"""

import argparse

from experiments import main_comparison
from moe_sdf.datasets import read_index

BASE = ["--K", "128", "--steps", "2000", "--lr", "1e-3", "--seeds", "0"]

# (tag, variants, overrides of BASE)
CONFIGS = [
    ("", ["moe", "mlp_param"], []),
    ("_K256", ["moe"], ["--K", "256"]),
    ("_K512", ["moe"], ["--K", "512"]),
    ("_steps5000", ["moe", "mlp_param"], ["--steps", "5000"]),
    ("_sigma2", ["moe"], ["--sigma-scale", "2"]),
    ("_sigma4", ["moe"], ["--sigma-scale", "4"]),
    ("_lr5e-4", ["moe", "mlp_param"], ["--lr", "5e-4"]),
    ("_lr2e-3", ["moe", "mlp_param"], ["--lr", "2e-3"]),
    # confirmation of the combined choice (5000 steps + lr 2e-3, MoE with K=256; the MLP is
    # parameter-matched to the K=256 MoE)
    ("_final", ["moe", "mlp_param"], ["--K", "256", "--steps", "5000", "--lr", "2e-3"]),
]


def _with(base, overrides):
    args = list(base)
    for i in range(0, len(overrides), 2):
        flag, val = overrides[i], overrides[i + 1]
        if flag in args:
            args[args.index(flag) + 1] = val
        else:
            args += [flag, val]
    return args


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/thingi10k")
    ap.add_argument("--out", default="results/tuning")
    ap.add_argument("--shape-ids", nargs="*", default=None,
                    help="development shapes; default: the last 3 shapes of index.csv")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    ids = args.shape_ids or [e["shape_id"] for e in read_index(args.data)[-3:]]
    print(f"tuning shapes (exclude them from the final evaluation): {' '.join(ids)}", flush=True)
    for tag, variants, overrides in CONFIGS:
        print(f"\n### config {tag or '_base'}: {' '.join(overrides) or 'base'}", flush=True)
        main_comparison.main(["--data", args.data, "--out", args.out, "--device", args.device, "--no-summary",
                              "--shape-ids", *ids, "--variants", *variants, "--tag", tag, *_with(BASE, overrides)])
    main_comparison.main(["--stage", "summary", "--out", args.out])


if __name__ == "__main__":
    main()
