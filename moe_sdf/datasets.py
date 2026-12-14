"""Part (d): ShapeNet / Thingi10K loading and preprocessing (report Sec. 4, "Datasets").

Pipeline for one mesh (`prepare_shape`):
  1. load and normalize into [-0.9, 0.9]^3 (data.normalize_mesh, same as Parts (a)-(c));
  2. clean: merge duplicate vertices, drop degenerate / duplicate faces, make the face
     winding consistent (trimesh.repair.fix_normals);
  3. choose the inside/outside test:
       libigl installed     -> generalized winding number ("winding"): fast, exact on watertight
                               meshes and robust on meshes with holes (recommended);
       otherwise watertight -> ray casting ("contains"), exact but slow;
       neither possible     -> the shape is skipped (we never fall back to the unreliable
                               closest-face-normal sign);
  4. sample surface points with *outward* normals. Face normals of ShapeNet meshes are often
     flipped; for non-watertight meshes each sample normal is oriented with the winding
     number (pointing from inside to outside). The first-order experts n_j^T (x - p_j) and the
     curvature estimate of Part (b) both depend on this orientation;
  5. compute ground truth and store everything in one .npz:
       training pool   surface_points/normals, volume_points/sdf      (seed s)
       evaluation      volume points/sdf from an independent draw     (seed s + 10000)
                       gt_surface_points/normals (dense, for Chamfer / F-score / NC)
                       iou_points/sdf (uniform in [-1, 1]^3, for IoU)
"""

import csv
import time
from pathlib import Path

import numpy as np

from .data import DEFAULT_NOISE_SCALES, ShapeData, _near_and_box, mesh_sdf, normalize_mesh, winding_number

MESH_EXTENSIONS = (".obj", ".off", ".ply", ".stl")

# ShapeNetCore synset ids of common categories.
SHAPENET_SYNSETS = {
    "airplane": "02691156", "bench": "02828884", "cabinet": "02933112", "car": "02958343",
    "chair": "03001627", "display": "03211117", "lamp": "03636649", "loudspeaker": "03691459",
    "rifle": "04090263", "sofa": "04256520", "table": "04379243", "telephone": "04401088",
    "watercraft": "04530566",
}


# ------------------------------------------------------------------- discovery
def find_meshes(root, dataset: str, categories=None):
    """List (shape_id, path, category) for a dataset folder.

    shapenet:  ShapeNetCore v2 (<synset>/<id>/models/model_normalized.obj) or v1 (<synset>/<id>/model.obj);
               `categories` are names from SHAPENET_SYNSETS or raw synset ids.
    thingi10k: any mesh file below root (e.g. Thingi10K/raw_meshes/<id>.stl); category "thingi10k".
    folder:    any mesh file below root; the category is the parent folder name.
    builtin:   the meshes of `builtin_mesh` (root is ignored; `categories` selects shapes), for smoke tests.
    """
    root = Path(root)
    out = []
    if dataset == "shapenet":
        synsets = [SHAPENET_SYNSETS.get(c, c) for c in categories] if categories else sorted(
            p.name for p in root.iterdir() if p.is_dir())
        name_of = {v: k for k, v in SHAPENET_SYNSETS.items()}
        for syn in synsets:
            for model_dir in sorted((root / syn).glob("*")):
                for rel in ("models/model_normalized.obj", "model.obj"):
                    if (model_dir / rel).exists():
                        out.append((f"{syn}_{model_dir.name}", model_dir / rel, name_of.get(syn, syn)))
                        break
    elif dataset == "builtin":
        out = [(name, name, "builtin") for name in (categories or BUILTIN_SHAPES)]
    elif dataset in ("thingi10k", "folder"):
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() in MESH_EXTENSIONS:
                cat = "thingi10k" if dataset == "thingi10k" else p.parent.name
                out.append((p.stem if dataset == "thingi10k" else f"{cat}_{p.stem}", p, cat))
    else:
        raise ValueError(f"unknown dataset {dataset!r}; use shapenet, thingi10k, folder or builtin")
    return out


BUILTIN_SHAPES = ("sphere", "box", "cylinder", "capsule")


def builtin_mesh(name):
    """Small watertight meshes for smoke tests of the whole pipeline (no dataset download needed)."""
    import trimesh

    from .data import primitive_mesh

    if name in ("box", "cylinder"):
        return primitive_mesh(name)
    if name == "sphere":
        return normalize_mesh(trimesh.creation.icosphere(subdivisions=4, radius=0.5))
    if name == "capsule":
        return normalize_mesh(trimesh.creation.capsule(height=0.8, radius=0.25))
    raise ValueError(f"unknown builtin shape {name!r}; available: {BUILTIN_SHAPES}")


# ------------------------------------------------------------------- cleaning
def clean_mesh(mesh):
    """Merge vertices, drop degenerate/duplicate faces and make the winding consistent. In place."""
    import trimesh

    mesh.merge_vertices()
    if hasattr(mesh, "nondegenerate_faces"):  # trimesh >= 4
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
    else:  # older trimesh
        mesh.remove_degenerate_faces()
        mesh.remove_duplicate_faces()
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)  # consistent winding; outward if the mesh is watertight
    return mesh


def _has_libigl() -> bool:
    try:
        import igl  # noqa: F401
        return True
    except ImportError:
        return False


def choose_sign_method(mesh, requested: str = "auto") -> str | None:
    """'winding' whenever libigl is installed (fast, and exact for watertight meshes);
    otherwise 'contains' (slow ray casting) for watertight meshes, else None (skip)."""
    if requested != "auto":
        return requested
    if _has_libigl():
        return "winding"
    return "contains" if mesh.is_watertight else None


def fast_mesh_sdf(mesh, points, sign_method: str) -> np.ndarray:
    """mesh_sdf (positive outside) with libigl's AABB tree for the distances when available.

    trimesh's closest-point query and ray casting are pure Python/rtree and take minutes
    for ~10^5 points; libigl does the same in about a second.
    """
    if not _has_libigl():
        return mesh_sdf(mesh, points, sign_method=sign_method)
    import igl

    v = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    f = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    q = np.ascontiguousarray(points, dtype=np.float64)
    out = igl.point_mesh_squared_distance(q, v, f)
    dist = np.sqrt(np.maximum(np.asarray(out[0]).reshape(-1), 0.0))
    if sign_method == "winding":
        inside = np.abs(winding_number(mesh, q)) > 0.5  # orientation-agnostic (see surface_samples)
    elif sign_method == "contains":
        inside = mesh.contains(q)
    else:
        return mesh_sdf(mesh, points, sign_method=sign_method)
    return np.where(inside, -dist, dist).astype(np.float32)


def surface_samples(mesh, n: int, seed: int, sign_method: str, eps: float = 1e-3):
    """Area-uniform surface samples with outward unit normals.

    For the winding-number method, each face normal is flipped where the winding number
    is larger on its positive side (i.e. the normal points inwards).
    """
    import trimesh

    pts, fi = trimesh.sample.sample_surface(mesh, n, seed=seed)
    nrm = np.asarray(mesh.face_normals[fi], dtype=np.float64)
    if sign_method == "winding":
        # |w| is used so that meshes whose faces are all inverted (w ~ -1 inside, common in
        # ShapeNet) are handled too; with signed w they would test as "all outside".
        w_plus = np.abs(winding_number(mesh, pts + eps * nrm))
        w_minus = np.abs(winding_number(mesh, pts - eps * nrm))
        nrm[w_plus > w_minus] *= -1
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-12)
    return pts.astype(np.float32), nrm.astype(np.float32)


def make_watertight(mesh, res: int = 192, box: float = 1.0):
    """Watertight proxy of a messy mesh: marching cubes on the |winding number| field at 1/2.

    ShapeNet meshes are open, partly inverted and contain interior faces, so surface samples on
    them are partly *inside* the solid and no inside/outside test is consistent with them. As
    in common SDF/occupancy pipelines (DeepSDF, Occupancy Networks), we therefore replace each
    mesh by the outer boundary of its solid, extracted on a res^3 grid (cell 2*box/(res-1)).
    Returns None if the field has no 1/2 crossing.
    """
    import trimesh
    from skimage.measure import marching_cubes

    t = np.linspace(-box, box, res)
    grid = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    w = np.abs(winding_number(mesh, grid)).reshape(res, res, res)
    if not (w.min() < 0.5 < w.max()):
        return None
    verts, faces, _, _ = marching_cubes(w, level=0.5, spacing=(2 * box / (res - 1),) * 3)
    wt = trimesh.Trimesh(verts - box, faces, process=True)
    trimesh.repair.fix_normals(wt)  # outward, consistent winding (the result is closed)
    return wt


# ------------------------------------------------------------------ preparation
def prepare_shape(path, out_file, n_surface=100_000, n_near=100_000, n_box=25_000, n_eval_near=20_000, n_eval_box=5_000,
                  n_gt_surface=200_000, n_iou=100_000, noise_scales=DEFAULT_NOISE_SCALES, box=1.0, sign_method="auto",
                  require_watertight=False, watertight_res=0, seed=0) -> dict:
    """Preprocess one mesh into `out_file` (.npz). Returns an info dict (status 'ok' or 'skipped: ...')."""
    import trimesh

    t0 = time.time()
    mesh = path.copy() if isinstance(path, trimesh.Trimesh) else trimesh.load(path, force="mesh")
    if len(mesh.faces) == 0:
        return {"status": "skipped: empty mesh"}
    mesh = clean_mesh(normalize_mesh(mesh))
    info = {"n_faces": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight),
            "n_components": int(len(mesh.split(only_watertight=False)))}
    if watertight_res and not mesh.is_watertight:
        if not _has_libigl():
            return {**info, "status": "skipped: watertight conversion needs libigl"}
        mesh = make_watertight(mesh, res=watertight_res, box=box)
        if mesh is None:
            return {**info, "status": "skipped: watertight conversion found no solid"}
        info.update(watertight_from=f"marching cubes {watertight_res}^3", n_faces_watertight=int(len(mesh.faces)))
    if require_watertight and not mesh.is_watertight:
        return {**info, "status": "skipped: not watertight"}
    method = choose_sign_method(mesh, sign_method)
    if method is None:
        return {**info, "status": "skipped: not watertight and libigl not installed"}
    info["sign_method"] = method

    rng = np.random.default_rng(seed)
    sp, sn = surface_samples(mesh, n_surface, seed, method)
    vol = _near_and_box(sp, n_near, n_box, noise_scales, box, rng)
    vsdf = fast_mesh_sdf(mesh, vol, method)

    rng_e = np.random.default_rng(seed + 10_000)
    gp, gn = surface_samples(mesh, n_gt_surface, seed + 10_000, method)
    evol = _near_and_box(gp, n_eval_near, n_eval_box, noise_scales, box, rng_e)
    esdf = fast_mesh_sdf(mesh, evol, method)
    iou_pts = rng_e.uniform(-box, box, size=(n_iou, 3)).astype(np.float32)
    iou_sdf = fast_mesh_sdf(mesh, iou_pts, method)

    # Sanity check of the sign: the surface samples' outward offsets must test as outside.
    probe = fast_mesh_sdf(mesh, sp[:2000] + 0.01 * sn[:2000], method)
    info["sign_check"] = float((probe > 0).mean())

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, surface_points=sp, surface_normals=sn, volume_points=vol, volume_sdf=vsdf,
                        eval_volume_points=evol, eval_volume_sdf=esdf, gt_surface_points=gp, gt_surface_normals=gn,
                        iou_points=iou_pts, iou_sdf=iou_sdf)
    info.update(status="ok", seconds=round(time.time() - t0, 1),
                inside_fraction=float((iou_sdf < 0).mean()))
    return info


def load_prepared(npz_file):
    """Return (ShapeData for training, evaluation dict for evaluate.evaluate_all)."""
    z = np.load(npz_file)
    name = Path(npz_file).stem
    shape = ShapeData(z["surface_points"], z["surface_normals"], z["volume_points"], z["volume_sdf"], name)
    ev = {"volume_points": z["eval_volume_points"], "volume_sdf": z["eval_volume_sdf"],
          "gt_surface_points": z["gt_surface_points"], "gt_surface_normals": z["gt_surface_normals"],
          "iou_points": z["iou_points"], "iou_sdf": z["iou_sdf"]}
    return shape, ev


def read_index(data_dir):
    """Rows of <data_dir>/index.csv with status 'ok'."""
    path = Path(data_dir) / "index.csv"
    with path.open() as f:
        return [r for r in csv.DictReader(f) if r["status"] == "ok"]


__all__ = ["find_meshes", "clean_mesh", "choose_sign_method", "surface_samples", "prepare_shape", "load_prepared",
           "read_index", "builtin_mesh", "make_watertight", "SHAPENET_SYNSETS", "BUILTIN_SHAPES"]


def perturb_normals(normals, noise_deg: float = 0.0, flip_frac: float = 0.0, seed: int = 0) -> np.ndarray:
    """Corrupt unit normals to study sensitivity to normal quality (report Sec. 4, Discussion).

    Each normal is rotated by an angle |N(0, noise_deg)| (degrees) towards a uniformly random
    tangent direction; then a fraction flip_frac of the normals is reversed (orientation errors).
    Returns a new (N, 3) float32 array of unit vectors; the input is not modified.
    """
    n = np.asarray(normals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    out = n.copy()
    if noise_deg > 0:
        r = rng.normal(size=n.shape)
        t = r - (r * n).sum(1, keepdims=True) * n  # random tangent direction
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        theta = np.abs(rng.normal(scale=np.deg2rad(noise_deg), size=(len(n), 1)))
        out = np.cos(theta) * n + np.sin(theta) * t
    if flip_frac > 0:
        flip = rng.random(len(n)) < flip_frac
        out[flip] *= -1
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out.astype(np.float32)
