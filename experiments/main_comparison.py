"""Part (d): main comparison and ablations (report Sec. 4, Table 5).

For every prepared shape (experiments/prepare_data.py), variant, K and seed: train one model
with the shared training loop (moe_sdf.train.train, Eqs. 11-14), then evaluate it with
moe_sdf.evaluate.evaluate_all. One CSV row per run; finished runs are skipped, so an
interrupted run can simply be restarted.

Default MoE configuration (Parts (a)/(b)): shared residual, free keys, per-expert Gaussian
modulation, learned tau, FPS anchors, sigma_j initialized from the anchor spacing (Eq. 19).
Each ablation changes exactly one switch of Table 2.

Examples:
    # smoke test on the builtin shapes (a few minutes on CPU)
    python -m experiments.main_comparison --data data/builtin --variants moe mlp_param --K 64 --steps 200 --res 64

    # main table
    python -m experiments.main_comparison --data data/shapenet data/thingi10k --variants main --K 256 --seeds 0 1 2

    # ablations (Table 5) on a subset, then the K sweep
    python -m experiments.main_comparison --data data/shapenet --variants ablations --max-shapes 10
    python -m experiments.main_comparison --data data/shapenet --variants moe linear --K 64 128 256 512 1024

    # tables (mean +- std over shapes and seeds) and LaTeX rows
    python -m experiments.main_comparison --stage summary
"""

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from moe_sdf.anchors import nearest_anchor_sigma, select_anchors
from moe_sdf.baseline import MLPSDF, count_params, matched_baselines, mlp_macs, moe_query_macs
from moe_sdf.config import LossConfig, ModelConfig
from moe_sdf.datasets import load_prepared, perturb_normals, read_index
from moe_sdf.evaluate import evaluate_all, torch_query_fn
from moe_sdf.linear_attention import LinearMoESDF
from moe_sdf.model import MoESDF
from moe_sdf.train import pick_device, train

DEFAULT_CFG = ModelConfig(modulation="gaussian_per_expert")
CURVATURE_MU = 0.75  # value used in Part (b)'s training runs (anchors.DEFAULT_MU is 0.25)

# name -> what differs from the default. kind: moe | shared_basis | mlp_param | mlp_compute
VARIANTS = {
    # main comparison
    "moe": dict(kind="moe"),
    "mlp_param": dict(kind="mlp_param"),
    "mlp_compute": dict(kind="mlp_compute"),
    # Part (c): shared-basis model, exact attention; cached linear attention is evaluated
    # on the same trained weights for every m in --linear-m (rows "linear_m<m>").
    "linear": dict(kind="shared_basis"),
    # ablations, one switch each (Table 2 / Table 5)
    "mod_none": dict(kind="moe", cfg=dict(modulation="none")),
    "mod_gauss_shared": dict(kind="moe", cfg=dict(modulation="gaussian_shared")),
    "mod_polynomial": dict(kind="moe", cfg=dict(modulation="polynomial")),
    "mod_freeform": dict(kind="moe", cfg=dict(modulation="freeform")),
    "mod_unrenormalized": dict(kind="moe", cfg=dict(modulation="unrenormalized")),
    "independent_experts": dict(kind="moe", cfg=dict(residual="independent")),
    "tied_keys": dict(kind="moe", cfg=dict(keys="tied")),
    "fixed_tau": dict(kind="moe", cfg=dict(learn_tau=False)),
    "sigma_constant": dict(kind="moe", sigma="constant"),
    "anchor_uniform": dict(kind="moe", anchor="uniform"),
    "anchor_kmeans": dict(kind="moe", anchor="kmeans"),
    "anchor_curvature_fps": dict(kind="moe", anchor="curvature_fps"),
    "no_eikonal": dict(kind="moe", loss=dict(use_eik=False)),
    "no_surface_loss": dict(kind="moe", loss=dict(use_surf=False)),
}
GROUPS = {
    "main": ["moe", "mlp_param", "mlp_compute", "linear"],
    "ablations": ["moe", "mod_none", "mod_gauss_shared", "mod_polynomial", "mod_freeform", "mod_unrenormalized",
                  "independent_experts", "tied_keys", "fixed_tau", "sigma_constant", "anchor_uniform", "anchor_kmeans",
                  "anchor_curvature_fps", "no_eikonal", "no_surface_loss"],
}


# ----------------------------------------------------------------- CSV helpers
def _read(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def _append(path, row, fields):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


FIELDS = ["dataset", "shape", "category", "variant", "K", "seed", "steps", "m", "n_params", "macs", "width",
          "chamfer_l1", "chamfer_l2", "fscore@0.01", "fscore@0.02", "normal_consistency", "iou", "sdf_mae_all",
          "sdf_mae_near", "latency_ms", "latency_points", "cache_ms", "mesh_ok", "train_seconds", "final_loss", "device"]


# ------------------------------------------------------------------ one run
def build_model(spec, shape, K, seed, args):
    """Returns (model, info) for one variant on one shape."""
    cfg = replace(DEFAULT_CFG, **spec.get("cfg", {}))
    kind = spec["kind"]
    if kind in ("mlp_param", "mlp_compute"):
        ref = MoESDF(np.zeros((K, 3), np.float32), np.tile([0, 0, 1.0], (K, 1)).astype(np.float32), DEFAULT_CFG)
        m = matched_baselines(ref, DEFAULT_CFG, K, layers=args.mlp_layers)
        width = m["param_matched_width"] if kind == "mlp_param" else m["compute_matched_width"]
        model = MLPSDF(hidden=width, layers=args.mlp_layers)
        return model, {"width": width, "macs": mlp_macs(width, args.mlp_layers)}

    method = spec.get("anchor", args.anchor_method)
    opts = {"mu": CURVATURE_MU} if method in ("curvature_weighted", "curvature_fps") else {}
    if method == "kmeans":
        opts["fit_points"] = 20_000
    p, n = select_anchors(shape.surface_points, shape.surface_normals, K, method=method, seed=seed, **opts)
    sigma = None  # None: cfg.sigma_init (constant)
    if spec.get("sigma", "nearest") == "nearest":
        sigma = nearest_anchor_sigma(p) * args.sigma_scale
    if kind == "shared_basis":
        model = LinearMoESDF(p, n, cfg, rank=args.linear_rank, sigma_init=sigma)
        return model, {"macs": ""}
    return MoESDF(p, n, cfg, sigma_init=sigma), {"macs": moe_query_macs(cfg, K)}


def run_one(spec, variant, shape, ev, K, seed, args, dev):
    loss_cfg = replace(LossConfig(), **spec.get("loss", {}))
    torch.manual_seed(seed)
    model, info = build_model(spec, shape, K, seed, args)
    t0 = time.time()
    model, history = train(shape, DEFAULT_CFG, loss_cfg, steps=args.steps, lr=args.lr, batch_volume=args.batch_volume,
                           batch_surface=args.batch_volume // 4, seed=seed, device=dev, verbose=args.verbose,
                           log_every=max(args.steps // 10, 1), model=model)
    base = {"K": K, "seed": seed, "steps": args.steps,
            "n_params": count_params(model), "train_seconds": round(time.time() - t0, 1),
            "final_loss": history[-1]["total"], "device": str(dev), **info}
    model.eval()
    rows = [{**base, "variant": variant, "m": "",
             **evaluate_all(torch_query_fn(model), ev, res=args.res, seed=seed)}]
    if spec["kind"] == "shared_basis":
        for m in args.linear_m:
            t1 = time.perf_counter()
            cache = model.prepare(m=m, seed=seed)
            cache_ms = 1000 * (time.perf_counter() - t1)
            rows.append({**base, "variant": f"linear_m{m}", "m": m, "cache_ms": round(cache_ms, 3),
                         **evaluate_all(torch_query_fn(model, cache=cache), ev, res=args.res, seed=seed)})
    if args.save_models:
        out = Path(args.out) / "models"
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "variant": variant, "K": K, "seed": seed},
                   out / f"{shape.name}_{variant}_K{K}_s{seed}.pt")
    return rows


def stage_run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    done = {(r["dataset"], r["shape"], r["variant"], r["K"], r["seed"], r["steps"]) for r in _read(csv_path)}
    dev = pick_device(args.device)
    variants = [v for name in args.variants for v in GROUPS.get(name, [name])]
    variants = list(dict.fromkeys(variants))  # dedupe, keep order
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; available: {sorted(VARIANTS)} or groups {sorted(GROUPS)}")
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2))

    for data_dir in args.data:
        dataset = Path(data_dir).name
        index = read_index(data_dir)
        if args.shape_ids:
            index = [e for e in index if e["shape_id"] in set(args.shape_ids)]
        if args.exclude_ids:
            index = [e for e in index if e["shape_id"] not in set(args.exclude_ids)]
        index = index[: args.max_shapes]
        print(f"[{dataset}] {len(index)} shapes, variants {variants}, K {args.K}, seeds {args.seeds}, device {dev}", flush=True)
        for entry in index:
            shape = ev = None
            for K in args.K:
                for variant in variants:
                    for seed in args.seeds:
                        name = variant + args.tag
                        key = (dataset, entry["shape_id"], name, str(K), str(seed), str(args.steps))
                        if key in done:
                            continue
                        if shape is None:
                            shape, ev = load_prepared(Path(data_dir) / entry["file"])
                            shape.name = entry["shape_id"]
                            if args.normal_noise_deg > 0 or args.normal_flip_frac > 0:
                                # corrupt the *training* normals only (anchors + normal loss); evaluation stays clean.
                                # Same corruption for every variant and seed of this shape.
                                shape.surface_normals = perturb_normals(
                                    shape.surface_normals, args.normal_noise_deg, args.normal_flip_frac,
                                    seed=12345)
                        try:
                            rows = run_one(VARIANTS[variant], variant, shape, ev, K, seed, args, dev)
                            for r in rows:
                                r["variant"] += args.tag
                        except RuntimeError as e:  # CUDA and MPS out-of-memory errors are RuntimeErrors
                            if "out of memory" not in str(e).lower():
                                raise
                            print(f"  out of memory: {variant} K={K}; skipped, lower --batch-volume", flush=True)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            continue
                        for r in rows:
                            r.update(dataset=dataset, shape=entry["shape_id"], category=entry["category"])
                            _append(csv_path, r, FIELDS)
                            print("  " + " ".join(f"{k}={_fmt(r.get(k))}" for k in
                                                  ["shape", "variant", "K", "seed", "chamfer_l1", "fscore@0.01", "iou",
                                                   "sdf_mae_near", "latency_ms", "train_seconds"]), flush=True)
                        done.add(key)
    if not args.no_summary:
        stage_summary(args)


# --------------------------------------------------------------------- summary
def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


SUMMARY_METRICS = [  # (column, label, scale, higher_is_better)
    ("chamfer_l1", "CD-L1 x1e3", 1e3, False),
    ("fscore@0.01", "F@0.01", 1.0, True),
    ("iou", "IoU", 1.0, True),
    ("normal_consistency", "NC", 1.0, True),
    ("sdf_mae_near", "MAE-near x1e3", 1e3, False),
    ("latency_ms", "latency ms", 1.0, False),
    ("n_params", "params", 1.0, False),
]


def stage_summary(args):
    rows = _read(Path(args.out) / "results.csv")
    if not rows:
        print("no results yet")
        return
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["variant"], int(r["K"])), []).append(r)
    datasets = sorted({k[0] for k in groups})
    for ds in datasets:
        print(f"\n=== {ds}  (mean ± std over shapes x seeds; n = number of runs)")
        header = f"{'variant':24s}{'K':>6s}{'n':>5s}" + "".join(f"{lab:>20s}" for _, lab, _, _ in SUMMARY_METRICS)
        print(header)
        for (d, variant, K), rs in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][1])):
            if d != ds:
                continue
            cells = []
            for col, _, scale, _ in SUMMARY_METRICS:
                vals = np.array([float(r[col]) for r in rs if r.get(col) not in ("", None)], dtype=float) * scale
                vals = vals[np.isfinite(vals)]
                cells.append("--" if len(vals) == 0 else f"{vals.mean():.4g} ± {vals.std():.2g}")
            failed = sum(r.get("mesh_ok") == "False" for r in rs)
            note = f"  ({failed} meshing failures)" if failed else ""
            print(f"{variant:24s}{K:>6d}{len(rs):>5d}" + "".join(f"{c:>20s}" for c in cells) + note)

    print("\n% LaTeX rows for Table 5 (Chamfer-L1 x1e3 | F-score@0.01 | latency ms), first dataset")
    for (d, variant, K), rs in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][1])):
        if d != datasets[0]:
            continue
        def mean(col, scale=1.0):
            v = np.array([float(r[col]) for r in rs if r.get(col) not in ("", None)]) * scale
            v = v[np.isfinite(v)]
            return f"{v.mean():.3f}" if len(v) else "--"
        print(f"{variant} ($K={K}$) & {mean('chamfer_l1', 1e3)} & {mean('fscore@0.01')} & {mean('latency_ms')} \\\\")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["run", "summary"], default="run")
    ap.add_argument("--data", nargs="+", default=["data/builtin"], help="folders written by experiments.prepare_data")
    ap.add_argument("--variants", nargs="+", default=["main"], help=f"variant names or groups {sorted(GROUPS)}")
    ap.add_argument("--K", nargs="+", type=int, default=[256])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-shapes", type=int, default=None)
    ap.add_argument("--shape-ids", nargs="*", default=None, help="only these shapes (e.g. the tuning shapes)")
    ap.add_argument("--exclude-ids", nargs="*", default=None, help="skip these shapes (e.g. exclude the tuning shapes)")
    ap.add_argument("--sigma-scale", type=float, default=1.0, help="multiply the spacing-based sigma_j init (Eq. 19)")
    ap.add_argument("--normal-noise-deg", type=float, default=0.0,
                    help="rotate training normals by |N(0, deg)| degrees (normal-quality study)")
    ap.add_argument("--normal-flip-frac", type=float, default=0.0,
                    help="reverse this fraction of the training normals (normal-quality study)")
    ap.add_argument("--tag", default="", help="suffix appended to variant names, to tell tuning configurations apart")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-volume", type=int, default=2048, help="lower this if a large K runs out of memory")
    ap.add_argument("--anchor-method", default="fps", help="default anchor selection (Part (b) recommends fps)")
    ap.add_argument("--mlp-layers", type=int, default=8)
    ap.add_argument("--linear-m", nargs="+", type=int, default=[64, 128, 512], help="random features for Part (c)")
    ap.add_argument("--linear-rank", type=int, default=16, help="B, the shared-basis size of Part (c)")
    ap.add_argument("--res", type=int, default=128, help="marching-cubes grid resolution")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/main_comparison")
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.stage == "summary":
        stage_summary(args)
    else:
        stage_run(args)


if __name__ == "__main__":
    main()
