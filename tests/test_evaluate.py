"""Part (d): evaluation metrics, checked on analytic shapes (numpy only, no training)."""

import numpy as np
import pytest

from moe_sdf.evaluate import evaluate_all, extract_mesh, iou, sample_mesh, sdf_grid, surface_metrics

R = 0.5


def sphere(points, center=(0.0, 0.0, 0.0), radius=R):
    return np.linalg.norm(points - np.asarray(center), axis=1) - radius


def sphere_samples(n, rng, radius=R):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (radius * v).astype(np.float32), v.astype(np.float32)


def sphere_eval(rng):
    gp, gn = sphere_samples(50_000, rng)
    vol = rng.uniform(-1, 1, size=(20_000, 3)).astype(np.float32)
    iou_pts = rng.uniform(-1, 1, size=(50_000, 3)).astype(np.float32)
    return {"gt_surface_points": gp, "gt_surface_normals": gn, "volume_points": vol, "volume_sdf": sphere(vol),
            "iou_points": iou_pts, "iou_sdf": sphere(iou_pts)}


def test_marching_cubes_recovers_sphere():
    verts, faces = extract_mesh(sdf_grid(sphere, res=64))
    r = np.linalg.norm(verts, axis=1)
    assert np.abs(r - R).max() < 2 * 2.0 / 63  # within two grid cells
    pts, nrm = sample_mesh(verts, faces, 10_000, np.random.default_rng(0))
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1, atol=1e-4)
    assert np.abs(np.abs((nrm * pts).sum(1) / np.linalg.norm(pts, axis=1)) - 1).mean() < 0.02  # radial normals


def test_no_zero_crossing_returns_none():
    assert extract_mesh(sdf_grid(lambda x: np.ones(len(x), np.float32), res=16)) is None


def test_surface_metrics_perfect_and_shifted():
    rng = np.random.default_rng(0)
    gp, gn = sphere_samples(20_000, rng)
    pp, pn = sphere_samples(20_000, rng)
    same = surface_metrics(pp, pn, gp, gn)
    assert same["chamfer_l1"] < 0.01 and same["fscore@0.02"] > 0.99 and same["normal_consistency"] > 0.98
    shifted = surface_metrics(pp + np.array([0.05, 0, 0], np.float32), pn, gp, gn)
    assert shifted["chamfer_l1"] > 3 * same["chamfer_l1"]
    assert shifted["fscore@0.01"] < same["fscore@0.01"]


def test_iou():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-1, 1, size=(200_000, 3))
    assert iou(sphere(pts), sphere(pts)) == 1.0
    # two spheres of radius 0.5 at distance 0.5: analytic IoU = V_lens / (2 V - V_lens) = 5/27
    got = iou(sphere(pts, (0.25, 0, 0)), sphere(pts, (-0.25, 0, 0)))
    assert got == pytest.approx(5 / 27, abs=0.01)


def test_evaluate_all_on_exact_sdf():
    rng = np.random.default_rng(2)
    m = evaluate_all(sphere, sphere_eval(rng), res=64, n_surface=20_000)
    assert m["mesh_ok"]
    assert m["sdf_mae_all"] < 1e-6 and m["iou"] == 1.0
    assert m["chamfer_l1"] < 0.01 and m["fscore@0.02"] > 0.99
    assert m["latency_ms"] >= 0


def test_evaluate_all_reports_failed_meshing():
    rng = np.random.default_rng(3)
    m = evaluate_all(lambda x: np.ones(len(x), np.float32), sphere_eval(rng), res=16, n_surface=1000)
    assert not m["mesh_ok"] and m["chamfer_l1"] == float("inf") and m["fscore@0.01"] == 0.0
