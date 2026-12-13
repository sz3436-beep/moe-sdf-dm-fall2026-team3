"""Part (d): preprocess ShapeNet / Thingi10K meshes into training + evaluation files.

Each shape becomes <out>/<shape_id>.npz (see moe_sdf/datasets.py); <out>/index.csv lists every
mesh that was tried, with its status. Shapes are visited in a seeded random order, so the
selection is reproducible; already prepared shapes are skipped, so the script can be resumed.

Examples:
    # 5 ShapeNet categories, 10 shapes each
    python -m experiments.prepare_data --dataset shapenet --root /data/ShapeNetCore.v2 \
        --categories chair table airplane car lamp --per-category 10 --out data/shapenet

    # smoke test without any download (box, cylinder, sphere, capsule)
    python -m experiments.prepare_data --dataset builtin --out data/builtin --n-surface 20000

    # 30 Thingi10K shapes, watertight only (no libigl needed)
    python -m experiments.prepare_data --dataset thingi10k --root /data/Thingi10K/raw_meshes \
        --max-shapes 30 --require-watertight --out data/thingi10k
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from moe_sdf.datasets import builtin_mesh, find_meshes, prepare_shape

FIELDS = ["shape_id", "category", "path", "status", "watertight", "sign_method", "sign_check", "n_faces",
          "n_components", "inside_fraction", "seconds", "file", "watertight_from", "n_faces_watertight"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["shapenet", "thingi10k", "folder", "builtin"])
    ap.add_argument("--root", default=".", help="dataset folder (ignored for --dataset builtin)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", nargs="*", default=None, help="ShapeNet category names or synset ids")
    ap.add_argument("--per-category", type=int, default=None, help="successful shapes per category")
    ap.add_argument("--max-shapes", type=int, default=None, help="successful shapes in total")
    ap.add_argument("--max-faces", type=int, default=500_000, help="skip larger meshes (slow ground truth)")
    ap.add_argument("--require-watertight", action="store_true")
    ap.add_argument("--sign-method", default="auto", choices=["auto", "contains", "winding"])
    ap.add_argument("--n-surface", type=int, default=100_000, help="surface samples L (also the anchor candidates)")
    ap.add_argument("--min-sign-check", type=float, default=0.95,
                    help="skip shapes where fewer outward probes test as outside (broken inside/outside test)")
    ap.add_argument("--watertight-res", type=int, default=0,
                    help="replace non-watertight meshes by marching cubes of |winding number| on this grid "
                         "(recommended for ShapeNet, e.g. 192; 0 = off)")
    ap.add_argument("--min-inside-fraction", type=float, default=1e-3,
                    help="skip shapes whose inside region is (almost) empty: a broken inside/outside test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.csv"
    done = {}
    if index_path.exists():
        with index_path.open() as f:
            done = {r["shape_id"]: r for r in csv.DictReader(f)}

    meshes = find_meshes(args.root, args.dataset, args.categories)
    order = np.random.default_rng(args.seed).permutation(len(meshes))
    ok_per_cat = Counter(r["category"] for r in done.values() if r["status"] == "ok")
    print(f"found {len(meshes)} meshes; {sum(ok_per_cat.values())} already prepared", flush=True)

    new_file = not index_path.exists()
    with index_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for i in order:
            shape_id, path, cat = meshes[i]
            if args.max_shapes is not None and sum(ok_per_cat.values()) >= args.max_shapes:
                break
            if args.per_category is not None and ok_per_cat[cat] >= args.per_category:
                continue
            if shape_id in done:
                continue
            row = {"shape_id": shape_id, "category": cat, "path": str(path), "file": f"{shape_id}.npz"}
            try:
                import trimesh

                if args.dataset == "builtin":
                    path = builtin_mesh(shape_id)
                n_faces = len(path.faces) if isinstance(path, trimesh.Trimesh) else len(trimesh.load(path, force="mesh").faces)
                if n_faces > args.max_faces:
                    info = {"status": f"skipped: {n_faces} faces > --max-faces", "n_faces": n_faces}
                else:
                    info = prepare_shape(path, out / row["file"], n_surface=args.n_surface, sign_method=args.sign_method,
                                         require_watertight=args.require_watertight,
                                         watertight_res=args.watertight_res, seed=args.seed)
                    if info["status"] == "ok" and info["sign_check"] < args.min_sign_check:
                        (out / row["file"]).unlink(missing_ok=True)
                        info["status"] = f"skipped: sign check {info['sign_check']:.2f} < {args.min_sign_check}"
                    elif info["status"] == "ok" and info["inside_fraction"] < args.min_inside_fraction:
                        (out / row["file"]).unlink(missing_ok=True)
                        info["status"] = f"skipped: inside fraction {info['inside_fraction']:.4f} (inside test failed)"
            except Exception as e:  # keep going: one broken file should not stop the whole run
                info = {"status": f"error: {type(e).__name__}: {e}"[:200]}
            row.update(info)
            writer.writerow(row)
            f.flush()
            if row["status"] == "ok":
                ok_per_cat[cat] += 1
            print(f"{shape_id:40s} {row['status']}", flush=True)

    print("prepared per category:", dict(ok_per_cat))


if __name__ == "__main__":
    main()
