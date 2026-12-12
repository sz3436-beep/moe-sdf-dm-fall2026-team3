# MoE-SDF: Mixture-of-Experts Signed Distance Fields

Code for the Data Mining final project (Team 3). It implements **Part (a)** of the
report: the base MoE-SDF model, distance-modulated attention and the training
objective (report Secs. 3.1-3.5). The interfaces that Parts (b), (c) and (d)
plug into are in place.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q          # 90 tests, ~15 s
```

## Train a model

```bash
.venv/bin/python -m moe_sdf.train --shape torus --K 128 --steps 2000
.venv/bin/python -m moe_sdf.train --shape path/to/mesh.obj --modulation gaussian_shared
.venv/bin/python -m moe_sdf.train --help     # every design switch is a flag
```

`--shape` is `sphere`, `torus` (analytic, exact SDF) or a mesh file. Each run writes
`model.pt`, `config.json` and `metrics.json` (training curve and held-out SDF
error) to `runs/...`. The device is picked automatically (CUDA, then Apple MPS, then CPU).

From Python:

```python
from moe_sdf import ModelConfig, LossConfig, load_shape
from moe_sdf.train import train, evaluate

shape = load_shape("torus")
model, history = train(shape, ModelConfig(modulation="gaussian_per_expert"), LossConfig(), K=128, steps=2000)
```

## Where each part of the report lives

| Report | Code |
|---|---|
| Eq. (1) SDF, sign + outside | `data.py`: `mesh_sdf`, `pointcloud_sdf`, analytic `sphere` / `torus` |
| Anchors (p_j, n_j), Sec. 3.1 / 3.6 interface | `anchors.py`: `select_anchors` |
| Eq. (2)-(3) tangent plane + residual expert | `model.py`: `MoESDF.forward`, `MoESDF.residuals` |
| Eq. (4)-(5) attention mixture, q_phi, keys, tau | `model.py`: `query`, `keys`, `attention` |
| Eq. (6) shared context-conditioned residual | `ModelConfig(residual="shared")` |
| Independent experts | `ModelConfig(residual="independent")` (`BatchedMLP`) |
| Free / tied keys | `ModelConfig(keys="free" \| "tied")` |
| Eq. (7)-(8) distance modulation, logit form | `model.py`: `attention`; `penalties.py` |
| Penalties: Gaussian shared / per-expert, polynomial, free-form | `ModelConfig(modulation=...)` |
| Remark 2 negative control (no renormalization) | `ModelConfig(modulation="unrenormalized")` |
| Proposition 1 augmented query/keys | `MoESDF.augmented_qk` (checked numerically in the tests) |
| Sec. 3.4 training points | `data.py`: `ShapeData`, `from_mesh`, `from_pointcloud` |
| Eq. (11)-(14) loss | `losses.py`: `compute_loss`, `LossConfig` |
| Algorithm 1 | `MoESDF.forward` (vectorized over the K experts) |
| Table 2 design switches | `config.py`: `ModelConfig`, `LossConfig` |

### Implementation choices not fixed by the report

- **Residuals start at zero.** The last layer of h_j is zero-initialized, so an untrained
  model is exactly the attention-weighted blend of the anchors' tangent planes.
- **Squared distances.** Penalties are computed from r^2 = ||x - p_j||^2 (the polynomial and
  free-form ones use sqrt(r^2 + eps)), so the gradient stays finite when a query point
  coincides with an anchor.
- **Normalization.** Shapes are scaled into [-0.9, 0.9]^3; box samples come from [-1, 1]^3.
- **Defaults** (all overridable): d=32, q_phi 3x128, residual 2x64, dim(c)=16, tau=1 (learned),
  sigma_init=0.1, lambda_eik=0.1, lambda_surf=1, lambda_n=0.1, Adam lr 1e-3 with cosine decay.
- **Cost.** Each query evaluates all K experts, so memory grows with batch size x K.
  Lower `--batch-volume` if a large K does not fit.

## Part (b): anchor selection (report Sec. 3.6)

| Report | Code |
|---|---|
| Methods of Table 3 | `anchors.py`: `uniform`, `fps`, `curvature_weighted`, `kmeans`, `curvature_fps` (all in `ANCHOR_METHODS`) |
| Curvature estimate, Eq. (curv) | `anchors.estimate_curvature` |
| Sampling probabilities pi_i, Eq. (pi) | `anchors.sampling_probabilities` (uniform floor `mu`) |
| sigma_j^(0) from anchor spacing, Eq. (sigmainit) | `anchors.nearest_anchor_sigma` |
| Covering radius / mean coverage, Eq. (cover) | `anchor_metrics.coverage` |
| Density in curved vs. flat regions | `anchor_metrics.curvature_density_ratio` |
| Tangent-plane proxy f_0 | `anchor_metrics.tangent_plane_proxy`, `proxy_error` |

Any method can be used for training: `python -m moe_sdf.train --anchor-method fps`.
Built-in test shapes: `sphere`, `torus` (exact SDFs), `box`, `cylinder` (sharp edges).

Experiments (results go to `results/anchor_selection/*.csv`; interrupted runs resume):

```bash
.venv/bin/python -m experiments.anchor_selection --stage geometry   # no training, ~2 min
.venv/bin/python -m experiments.anchor_selection --stage train --K 64 256 --seeds 0 --steps 1000
.venv/bin/python -m experiments.anchor_selection --stage sigma --methods fps --K 256 --seeds 0
.venv/bin/python -m experiments.anchor_selection --stage summary    # tables + LaTeX rows
```

Training cost on an Apple-silicon Mac (MPS), batch 2048: about 0.18 s/step at K=64 and
0.43 s/step at K=256. K=1024 does not fit in memory at batch 2048 and is very slow at
smaller batches, so use a CUDA GPU (or a lower batch size and patience) for K=1024.

## Part (c): linear attention (report Sec. 3.7)

`moe_sdf/linear_attention.py` (`LinearMoESDF`), `tests/test_linear_attention.py`, `benchmark_linear.py`;
notes in `docs/PartC.md`, torus pilot results in `results/linear_attention/torus_pilot.csv`.

## Part (d): experiments, evaluation and baseline comparison (report Sec. 4)

| Report | Code |
|---|---|
| Datasets, preprocessing (normalization, cleaning, inside/outside test, outward normals) | `moe_sdf/datasets.py`, `experiments/prepare_data.py` |
| Regular SDF baseline f(x) = MLP(x), parameter- and compute-matched | `moe_sdf/baseline.py` |
| Chamfer, F-score, IoU, normal consistency, SDF error, latency | `moe_sdf/evaluate.py` |
| Main comparison, ablations (Table 5), K sweep, linear attention | `experiments/main_comparison.py` |

All models (MoE, Part (c)'s shared-basis model, MLP baseline) go through the same
`train.train(..., model=...)` loop, loss and data.

**1. Prepare data** (one `.npz` per shape plus `index.csv`; resumable):

```bash
# smoke test, no download needed
python -m experiments.prepare_data --dataset builtin --out data/builtin --n-surface 20000
# ShapeNetCore v2, 5 categories x 10 shapes
python -m experiments.prepare_data --dataset shapenet --root /path/ShapeNetCore.v2 \
    --categories chair table airplane car lamp --per-category 10 --out data/shapenet
# Thingi10K, 30 shapes
python -m experiments.prepare_data --dataset thingi10k --root /path/Thingi10K/raw_meshes --max-shapes 30 --out data/thingi10k
```

Inside/outside test: generalized winding number with libigl (fast; exact for watertight
meshes, robust for meshes with holes). Without libigl the code falls back to trimesh's ray
casting, which is slow and only works on watertight meshes (others are skipped). Surface normals are oriented outward (ShapeNet face normals are
often flipped), which the first-order experts and Part (b)'s curvature estimate rely on.
Shapes whose sign fails a sanity check are skipped and listed in `index.csv`.

**2. Run** (one CSV row per shape x variant x K x seed in `results/main_comparison/results.csv`; resumable):

```bash
python -m experiments.main_comparison --data data/builtin --variants moe mlp_param --K 64 --steps 200 --res 64 --seeds 0
python -m experiments.main_comparison --data data/shapenet data/thingi10k --variants main --K 256
python -m experiments.main_comparison --data data/shapenet --variants ablations --max-shapes 10
python -m experiments.main_comparison --data data/shapenet --variants moe linear --K 64 128 256 512 1024
python -m experiments.main_comparison --stage summary
```

Variant groups: `main` = MoE, parameter-matched MLP, compute-matched MLP, Part (c)
(exact shared-basis model plus cached linear attention for each `--linear-m`);
`ablations` = one switch of Table 2 at a time. `python -m experiments.main_comparison --help` lists all.
The default MoE uses Part (b)'s recommendation: FPS anchors with sigma_j initialized from
the anchor spacing (the plain `python -m moe_sdf.train` CLI uses a constant sigma instead).

Cost: about 0.4 s/step at K=256 on Apple MPS (Part (b)), so a 2000-step run takes ~13 min;
plan the number of shapes x variants x seeds accordingly, and use a CUDA GPU for K=1024.

## Open items

- **Team decision (Remark 1):** signed vs. unsigned distance. Signed is the default;
  `--unsigned` switches the ground truth.
- Part (c)'s cached path loses much accuracy at sharp attention (small sigma); see the report.
