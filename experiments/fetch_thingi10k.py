"""Part (d): download Thingi10K with the official `thingi10k` package and export a clean subset.

Thingi10K contains many broken meshes (open, self-intersecting, multiple components), so we
keep only solid, closed, single-component models without self-intersections, within a vertex
range, and pick a seeded random subset. Each model is written as <out>/<file_id>.ply; then run

    python -m experiments.prepare_data --dataset thingi10k --root <out> --out data/thingi10k

Example:
    pip install thingi10k
    python -m experiments.fetch_thingi10k --out raw/thingi10k --n 40
"""

import argparse
import csv
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw/thingi10k")
    ap.add_argument("--n", type=int, default=40, help="number of models to export")
    ap.add_argument("--min-vertices", type=int, default=1_000)
    ap.add_argument("--max-vertices", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", default=None, help="where the thingi10k package keeps its download")
    args = ap.parse_args(argv)

    sel = Path(args.out) / "selection.csv"
    if sel.exists() and sum(1 for _ in sel.open()) - 1 >= args.n:
        print(f"{sel} already lists {args.n} models; nothing to do")
        return

    import thingi10k
    import trimesh

    if args.cache_dir:
        thingi10k.init(cache_dir=args.cache_dir)
    else:
        thingi10k.init()
    filters = dict(num_vertices=(args.min_vertices, args.max_vertices), closed=True, num_components=1,
                   self_intersecting=False, solid=True)
    entries = list(thingi10k.dataset(**filters))
    print(f"{len(entries)} models pass the filters {filters}", flush=True)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(entries))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in order:
        if len(rows) >= args.n:
            break
        e = entries[i]
        try:
            v, f = thingi10k.load_file(e["file_path"])
            mesh = trimesh.Trimesh(vertices=np.asarray(v), faces=np.asarray(f), process=False)
            if len(mesh.faces) == 0:
                continue
            path = out / f"{e['file_id']}.ply"
            mesh.export(path)
            rows.append({"file_id": e["file_id"], "num_vertices": len(mesh.vertices), "num_faces": len(mesh.faces),
                         "license": e.get("license", ""), "file": path.name})
        except Exception as ex:  # skip unreadable files
            print(f"skip {e.get('file_id')}: {ex}", flush=True)
    with (out / "selection.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"exported {len(rows)} models to {out}")


if __name__ == "__main__":
    main()
