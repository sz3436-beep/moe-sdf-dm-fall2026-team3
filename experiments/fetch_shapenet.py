"""Part (d): download a few ShapeNetCore v2 categories from Hugging Face and extract a subset.

ShapeNetCore v2 is a gated dataset (https://huggingface.co/datasets/ShapeNet/ShapeNetCore):
request access first, then provide a read token in the HF_TOKEN environment variable (in
Colab: add it under Secrets, never paste it into a notebook cell). The dataset holds one zip
per category (synset); we download only the requested categories, pick a seeded random
subset of models per category and extract just their meshes
(<out>/<synset>/<model_id>/models/model_normalized.obj), then delete the zip.

    python -m experiments.fetch_shapenet --out raw/shapenet --categories airplane chair lamp sofa table --per-category 12
    python -m experiments.prepare_data --dataset shapenet --root raw/shapenet --out data/shapenet \
        --categories airplane chair lamp sofa table --per-category 4
"""

import argparse
import os
import re
import zipfile
from pathlib import Path

import numpy as np

from moe_sdf.datasets import SHAPENET_SYNSETS

MESH_RE = re.compile(r"(?:^|/)(\d{8})/([^/]+)/models/model_normalized\.obj$")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="raw/shapenet")
    ap.add_argument("--categories", nargs="+", default=["airplane", "chair", "lamp", "sofa", "table"])
    ap.add_argument("--per-category", type=int, default=12, help="models extracted per category (some are skipped later)")
    ap.add_argument("--download-dir", default="/content/shapenet_zips", help="local scratch space for the zips")
    ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set (ShapeNetCore is gated; see the module docstring)")
    out = Path(args.out)
    for cat in args.categories:
        syn = SHAPENET_SYNSETS.get(cat, cat)
        cat_dir = out / syn
        have = sorted(p.parent.parent.name for p in cat_dir.glob("*/models/model_normalized.obj"))
        if len(have) >= args.per_category:
            print(f"{cat} ({syn}): {len(have)} models already extracted; skipping download", flush=True)
            continue
        print(f"{cat} ({syn}): downloading {syn}.zip ...", flush=True)
        zpath = hf_hub_download("ShapeNet/ShapeNetCore", f"{syn}.zip", repo_type="dataset", token=token,
                                local_dir=args.download_dir)
        with zipfile.ZipFile(zpath) as zf:
            members = {}
            for name in zf.namelist():
                m = MESH_RE.search(name)
                if m and m.group(1) == syn:
                    members[m.group(2)] = name
            ids = sorted(members)
            pick = [ids[i] for i in np.random.default_rng(args.seed).permutation(len(ids))[: args.per_category]]
            for mid in pick:
                dst = cat_dir / mid / "models" / "model_normalized.obj"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(members[mid]))
        print(f"{cat} ({syn}): {len(ids)} models in the zip, extracted {len(pick)}", flush=True)
        if not args.keep_zips:
            Path(zpath).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
