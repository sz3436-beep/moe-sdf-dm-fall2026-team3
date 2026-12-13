"""Part (d): paired statistics for the main comparison.

Averages each model over seeds per shape, then compares MoE with each baseline shape by
shape: mean difference, wins/ties/losses and a two-sided Wilcoxon signed-rank test (the
shapes are the independent samples). Prints Markdown, ready to paste into the report notes.

    python -m experiments.analyze_main --csv results/main/results.csv
"""

import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

METRICS = [  # column, label, scale, higher is better
    ("chamfer_l1", "CD-L1 x1e3", 1e3, False),
    ("fscore@0.01", "F@0.01", 1.0, True),
    ("iou", "IoU", 1.0, True),
    ("normal_consistency", "NC", 1.0, True),
    ("sdf_mae_near", "MAE-near x1e3", 1e3, False),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/main/results.csv")
    ap.add_argument("--ref", default="moe")
    ap.add_argument("--baselines", nargs="+", default=["mlp_param", "mlp_compute"])
    ap.add_argument("--tie", type=float, default=0.01, help="relative difference below which a shape counts as a tie")
    args = ap.parse_args(argv)

    rows = list(csv.DictReader(open(args.csv)))
    per = defaultdict(lambda: defaultdict(list))  # variant -> shape -> rows
    for r in rows:
        per[r["variant"]][r["shape"]].append(r)

    def shape_means(variant, col, scale):
        return {s: np.mean([float(r[col]) for r in rs]) * scale for s, rs in per[variant].items()}

    print(f"## Paired comparison, {args.ref} vs baselines (per-shape means over seeds)\n")
    for base in args.baselines:
        shapes = sorted(set(per[args.ref]) & set(per[base]))
        print(f"### {args.ref} vs {base} ({len(shapes)} shapes)\n")
        print("| metric | " + args.ref + " mean | " + base + " mean | median diff | wins / ties / losses | Wilcoxon p |")
        print("|---|---|---|---|---|---|")
        for col, lab, scale, higher in METRICS:
            a, b = shape_means(args.ref, col, scale), shape_means(base, col, scale)
            x = np.array([a[s] for s in shapes])
            y = np.array([b[s] for s in shapes])
            gain = (x - y) if higher else (y - x)  # > 0: ref is better
            rel = np.abs(x - y) / np.maximum(np.abs(y), 1e-12)
            wins = int(((gain > 0) & (rel >= args.tie)).sum())
            losses = int(((gain < 0) & (rel >= args.tie)).sum())
            ties = len(shapes) - wins - losses
            p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
            print(f"| {lab} | {x.mean():.4g} | {y.mean():.4g} | {np.median(x - y):+.3g} | {wins} / {ties} / {losses} | {p:.3f} |")
        print()

    print("## Seed variability (mean over shapes of the per-shape std across seeds)\n")
    print("| variant | CD-L1 x1e3 | F@0.01 |")
    print("|---|---|---|")
    for v in [args.ref, *args.baselines]:
        sd_cd = np.mean([np.std([float(r["chamfer_l1"]) for r in rs]) * 1e3 for rs in per[v].values()])
        sd_f = np.mean([np.std([float(r["fscore@0.01"]) for r in rs]) for rs in per[v].values()])
        print(f"| {v} | {sd_cd:.3f} | {sd_f:.4f} |")
    print()

    print("## Per-shape F@0.01 (mean over seeds)\n")
    vs = [args.ref, *args.baselines]
    print("| shape | " + " | ".join(vs) + " |")
    print("|---|" + "---|" * len(vs))
    fs = {v: shape_means(v, "fscore@0.01", 1.0) for v in vs}
    for s in sorted(per[args.ref]):
        print(f"| {s} | " + " | ".join(f"{fs[v].get(s, float('nan')):.3f}" for v in vs) + " |")


if __name__ == "__main__":
    main()
