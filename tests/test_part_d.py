"""Part (d): baseline, data preparation and the experiment driver (needs torch and trimesh)."""

import csv

import numpy as np
import pytest
import torch

from moe_sdf import LossConfig, ModelConfig, load_shape
from moe_sdf.baseline import (MLPSDF, count_params, matched_baselines, mlp_macs, mlp_params, moe_query_macs,
                              width_for_macs, width_for_params)
from moe_sdf.datasets import builtin_mesh, load_prepared, prepare_shape
from moe_sdf.evaluate import torch_query_fn
from moe_sdf.model import MoESDF
from moe_sdf.train import train


def test_mlp_param_formula_and_matching():
    for h, layers in [(16, 2), (64, 8), (100, 5)]:
        assert count_params(MLPSDF(h, layers)) == mlp_params(h, layers)
    w = width_for_params(50_000, layers=8)
    assert abs(mlp_params(w, 8) - 50_000) <= mlp_params(w + 1, 8) - mlp_params(w, 8)
    w = width_for_macs(1_000_000, layers=8)
    assert abs(mlp_macs(w, 8) - 1_000_000) <= mlp_macs(w + 1, 8) - mlp_macs(w, 8)


def test_matched_baselines_against_moe():
    cfg = ModelConfig()
    K = 64
    moe = MoESDF(torch.randn(K, 3), torch.randn(K, 3), cfg)
    m = matched_baselines(moe, cfg, K)
    assert m["params_target"] == count_params(moe)
    assert m["macs_target"] == moe_query_macs(cfg, K)
    assert m["compute_matched_width"] > m["param_matched_width"]  # MoE spends more compute per parameter


def test_geometric_init_is_close_to_a_sphere():
    # The SAL initialization gives only a rough sphere (noise of order 0.1-0.2 inside the box),
    # so check its shape rather than its exact values: inside at the center, outside at the
    # box corners, and strongly correlated with ||x|| - r.
    torch.manual_seed(0)
    net = MLPSDF(hidden=256, layers=8, init_radius=0.5)
    x = 2 * torch.rand(4000, 3) - 1
    with torch.no_grad():
        f = net(x)
        f0 = net(torch.zeros(1, 3))
        corners = net(torch.tensor([[1.0, 1, 1], [-1, -1, -1], [1, -1, 1], [-1, 1, -1]]))
    target = x.norm(dim=1) - 0.5
    assert f0.item() < 0 and (corners > 0).all()
    assert torch.corrcoef(torch.stack([f, target]))[0, 1] > 0.9


def test_train_accepts_a_prebuilt_baseline():
    shape = load_shape("sphere", n_surface=2000, n_near=2000, n_box=500)
    model, hist = train(shape, ModelConfig(), LossConfig(), steps=20, batch_volume=256, batch_surface=64, device="cpu",
                        verbose=False, model=MLPSDF(hidden=32, layers=3))
    assert isinstance(model, MLPSDF) and np.isfinite(hist[-1]["total"])
    f = torch_query_fn(model)(np.zeros((5, 3), np.float32))
    assert f.shape == (5,)


def test_prepare_shape_box(tmp_path):
    info = prepare_shape(builtin_mesh("box"), tmp_path / "box.npz", n_surface=3000, n_near=3000, n_box=1000,
                         n_eval_near=2000, n_eval_box=500, n_gt_surface=5000, n_iou=5000)
    assert info["status"] == "ok" and info["watertight"] and info["sign_method"] in ("contains", "winding")
    assert info["sign_check"] > 0.99
    shape, ev = load_prepared(tmp_path / "box.npz")
    # convex shape centered at 0: outward normals point away from the center
    assert ((shape.surface_normals * shape.surface_points).sum(1) > 0).mean() > 0.99
    assert np.abs(shape.surface_points).max() <= 0.9 + 1e-5
    assert set(ev) == {"volume_points", "volume_sdf", "gt_surface_points", "gt_surface_normals", "iou_points", "iou_sdf"}
    assert 0 < (ev["iou_sdf"] < 0).mean() < 1


def test_flipped_faces_are_repaired(tmp_path):
    mesh = builtin_mesh("sphere")
    mesh.invert()  # all normals inward, as in many ShapeNet files
    info = prepare_shape(mesh, tmp_path / "s.npz", n_surface=2000, n_near=2000, n_box=500, n_eval_near=1000,
                         n_eval_box=200, n_gt_surface=2000, n_iou=2000)
    shape, _ = load_prepared(tmp_path / "s.npz")
    assert info["sign_check"] > 0.99
    assert ((shape.surface_normals * shape.surface_points).sum(1) > 0).mean() > 0.99


@pytest.mark.slow
def test_driver_end_to_end(tmp_path):
    from experiments import main_comparison, prepare_data

    data = tmp_path / "builtin"
    prepare_data.main(["--dataset", "builtin", "--categories", "box", "--out", str(data), "--n-surface", "3000"])
    out = tmp_path / "res"
    main_comparison.main(["--data", str(data), "--variants", "moe", "mlp_param", "linear", "--K", "16", "--seeds", "0",
                          "--steps", "5", "--batch-volume", "128", "--res", "24", "--linear-m", "8",
                          "--device", "cpu", "--out", str(out)])
    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["variant"] for r in rows} == {"moe", "mlp_param", "linear", "linear_m8"}
    # resuming does not repeat finished runs
    main_comparison.main(["--data", str(data), "--variants", "moe", "--K", "16", "--seeds", "0", "--steps", "5",
                          "--batch-volume", "128", "--res", "24", "--device", "cpu", "--out", str(out)])
    with (out / "results.csv").open() as f:
        assert len(list(csv.DictReader(f))) == len(rows)


def test_inverted_open_mesh_with_winding_number(tmp_path):
    pytest.importorskip("igl")
    mesh = builtin_mesh("sphere")
    mesh.update_faces(np.arange(len(mesh.faces)) % 50 != 0)  # punch holes: no longer watertight
    mesh.invert()  # and all faces inverted, as in many ShapeNet models
    info = prepare_shape(mesh, tmp_path / "s.npz", n_surface=2000, n_near=2000, n_box=500, n_eval_near=1000,
                         n_eval_box=200, n_gt_surface=2000, n_iou=4000, sign_method="winding")
    shape, ev = load_prepared(tmp_path / "s.npz")
    assert info["sign_check"] > 0.95
    assert 0.2 < info["inside_fraction"] < 0.6  # sphere of radius 0.9 in [-1, 1]^3: about 0.38
    assert ((shape.surface_normals * shape.surface_points).sum(1) > 0).mean() > 0.95


def test_perturb_normals_angles_and_flips():
    import numpy as np

    from moe_sdf.datasets import perturb_normals

    rng = np.random.default_rng(0)
    n = rng.normal(size=(5000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert np.allclose(perturb_normals(n), n, atol=1e-6)
    m = perturb_normals(n, noise_deg=10, seed=1)
    ang = np.degrees(np.arccos(np.clip((m * n).sum(1), -1, 1)))
    assert np.allclose(np.linalg.norm(m, axis=1), 1, atol=1e-5)
    assert 6 < ang.mean() < 10 and (ang > 90).mean() == 0
    f = perturb_normals(n, flip_frac=0.1, seed=1)
    assert abs(((f * n).sum(1) < 0).mean() - 0.1) < 0.02
