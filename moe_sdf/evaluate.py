"""Part (d): evaluation metrics (report Sec. 4, "Metrics").

Everything here works on a *query function* `f(points: np.ndarray (N, 3)) -> np.ndarray (N,)`,
so the same code evaluates the MoE-SDF, the shared-basis model of Part (c) (exact or
cached), the MLP baseline, or an analytic SDF in the tests. `torch_query_fn` wraps a
torch model.

Metrics
  surface (from marching cubes on a res^3 grid of f):
    chamfer_l1    0.5 * (mean d(pred -> gt) + mean d(gt -> pred))       (distances, not squared)
    chamfer_l2    mean d(pred -> gt)^2 + mean d(gt -> pred)^2
    fscore@t      harmonic mean of precision (pred within t of gt) and recall (gt within t of pred)
    normal_consistency  mean |n_pred . n_gt| of nearest neighbours, both directions
  volume (no meshing):
    iou           occupancy IoU, inside = sdf < 0, on uniform points in the bounding box
    sdf_mae_all / sdf_mae_near   mean |f - sdf| on held-out points, all / |sdf| < band
  cost:
    latency_ms    median time of one batched query (after warm-up)

All shapes are normalized into [-0.9, 0.9]^3 (data.normalize_mesh), so distances and the
F-score thresholds are in those units (bounding-box half-width 0.9).
"""

import time

import numpy as np
from scipy.spatial import cKDTree

DEFAULT_FSCORE_THRESHOLDS = (0.01, 0.02)


# ---------------------------------------------------------------- query functions
def torch_query_fn(model, device=None, chunk: int = 32768, cache=None):
    """Wrap a torch model as f(np.ndarray) -> np.ndarray.

    cache: for Part (c)'s LinearMoESDF, the result of model.prepare(m, seed); then the
    cached (linear-attention) path is used instead of the exact forward pass.
    """
    import torch

    if device is None:
        device = next(model.parameters()).device

    @torch.no_grad()
    def f(points):
        model.eval()
        out = []
        for i in range(0, len(points), chunk):
            x = torch.as_tensor(np.asarray(points[i : i + chunk]), dtype=torch.float32, device=device)
            y = model(x) if cache is None else model.predict_cached(x, cache)
            out.append(y.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    return f


# ---------------------------------------------------------------------- meshing
def sdf_grid(f, res: int = 128, bound: float = 1.0) -> np.ndarray:
    """Evaluate f on a res^3 grid over [-bound, bound]^3; returns (res, res, res), indexed [i, j, k] = (x, y, z)."""
    t = np.linspace(-bound, bound, res, dtype=np.float32)
    pts = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    return f(pts).reshape(res, res, res)


def extract_mesh(grid: np.ndarray, bound: float = 1.0, level: float = 0.0):
    """Marching cubes on the zero level set. Returns (vertices, faces), or None if f has no zero crossing."""
    from skimage.measure import marching_cubes

    if not (grid.min() < level < grid.max()):
        return None
    res = grid.shape[0]
    spacing = (2 * bound / (res - 1),) * 3
    verts, faces, _, _ = marching_cubes(grid, level=level, spacing=spacing)
    return verts - bound, faces


def sample_mesh(verts, faces, n: int, rng: np.random.Generator):
    """Area-weighted surface samples and their (unit) face normals."""
    tri = verts[faces]  # (F, 3, 3)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    keep = area > 0
    tri, cross, area = tri[keep], cross[keep], area[keep]
    fi = rng.choice(len(tri), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[fi]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    nrm = cross[fi] / area[fi, None]
    return pts.astype(np.float32), nrm.astype(np.float32)


# ---------------------------------------------------------------------- metrics
def surface_metrics(pred_pts, pred_nrm, gt_pts, gt_nrm, thresholds=DEFAULT_FSCORE_THRESHOLDS) -> dict:
    """Chamfer (L1, L2), F-score at each threshold, and normal consistency between two point sets."""
    d_pg, i_pg = cKDTree(gt_pts).query(pred_pts)  # pred -> gt (precision / accuracy)
    d_gp, i_gp = cKDTree(pred_pts).query(gt_pts)  # gt -> pred (recall / completeness)
    out = {
        "chamfer_l1": float(0.5 * (d_pg.mean() + d_gp.mean())),
        "chamfer_l2": float((d_pg ** 2).mean() + (d_gp ** 2).mean()),
    }
    for t in thresholds:
        prec, rec = float((d_pg < t).mean()), float((d_gp < t).mean())
        out[f"fscore@{t:g}"] = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    nc_pg = np.abs((pred_nrm * gt_nrm[i_pg]).sum(1)).mean()
    nc_gp = np.abs((gt_nrm * pred_nrm[i_gp]).sum(1)).mean()
    out["normal_consistency"] = float(0.5 * (nc_pg + nc_gp))
    return out


def iou(pred_sdf, gt_sdf) -> float:
    """Occupancy IoU with inside = sdf < 0."""
    a, b = np.asarray(pred_sdf) < 0, np.asarray(gt_sdf) < 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def sdf_errors(pred_sdf, gt_sdf, band: float = 0.05) -> dict:
    """Mean absolute SDF error, overall and near the surface (|sdf| < band, as in Part (b))."""
    err = np.abs(np.asarray(pred_sdf) - np.asarray(gt_sdf))
    near = np.abs(gt_sdf) < band
    return {"sdf_mae_all": float(err.mean()), "sdf_mae_near": float(err[near].mean()) if near.any() else float("nan")}


def latency_ms(f, points, warmup: int = 5, reps: int = 31) -> float:
    """Median wall time (ms) of f(points). f should synchronize (torch_query_fn copies to CPU, which does)."""
    for _ in range(warmup):
        f(points)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f(points)
        times.append(1000 * (time.perf_counter() - t0))
    return float(np.median(times))


# ------------------------------------------------------------------- everything
def evaluate_all(f, ev: dict, res: int = 128, n_surface: int = 100_000, thresholds=DEFAULT_FSCORE_THRESHOLDS,
                 band: float = 0.05, latency_points: int = 4096, seed: int = 0) -> dict:
    """All metrics for one trained model on one shape.

    ev: evaluation data of the shape (see datasets.EvalData / datasets.load_prepared), a dict with
        gt_surface_points, gt_surface_normals  dense samples of the ground-truth surface,
        volume_points, volume_sdf              held-out near-surface + box points,
        iou_points, iou_sdf                    uniform points in the box.
    Failed meshing (no zero crossing) gives chamfer = inf and F-score = 0.
    """
    rng = np.random.default_rng(seed)
    out = {}
    out.update(sdf_errors(f(ev["volume_points"]), ev["volume_sdf"], band))
    out["iou"] = iou(f(ev["iou_points"]), ev["iou_sdf"])

    t0 = time.perf_counter()
    mesh = extract_mesh(sdf_grid(f, res))
    out["mesh_seconds"] = round(time.perf_counter() - t0, 2)
    if mesh is None:
        out.update({"chamfer_l1": float("inf"), "chamfer_l2": float("inf"), "normal_consistency": 0.0,
                    **{f"fscore@{t:g}": 0.0 for t in thresholds}, "mesh_ok": False})
    else:
        pp, pn = sample_mesh(*mesh, n_surface, rng)
        gp, gn = ev["gt_surface_points"], ev["gt_surface_normals"]
        if len(gp) > n_surface:
            sel = rng.choice(len(gp), n_surface, replace=False)
            gp, gn = gp[sel], gn[sel]
        out.update(surface_metrics(pp, pn, gp, gn, thresholds))
        out["mesh_ok"] = True

    q = ev["volume_points"][:latency_points]
    out["latency_ms"] = latency_ms(f, q)
    out["latency_points"] = len(q)
    return out


__all__ = ["torch_query_fn", "sdf_grid", "extract_mesh", "sample_mesh", "surface_metrics", "iou", "sdf_errors",
           "latency_ms", "evaluate_all", "DEFAULT_FSCORE_THRESHOLDS"]
