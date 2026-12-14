# MoE-SDF: Mixture-of-Experts Signed Distance Fields

Repository: https://github.com/sz3436-beep/moe-sdf-dm-fall2026-team3

Code and materials for the Data Mining (Fall 2026) final project of Team 3,
"Mixture-of-Experts Signed Distance Fields". Every number in the report was produced
with this repository; the Colab notebook `colab_drive_run.ipynb` runs all experiments.

## Contributors

Each team member wrote, and is responsible for, the code of their own part:

| Member | Part | Report section | Code written by this member |
|---|---|---|---|
| Chih-Yu Chen (cc5390) | Base model and distance modulation | 3.1-3.5 | `moe_sdf/model.py`, `penalties.py`, `losses.py`, `data.py`, `train.py`, `config.py`, `tests/test_model.py`, `tests/test_data.py` |
| Leo Chen (zc2898) | Sub-sampling (anchor selection) methods | 3.6 | `moe_sdf/anchors.py`, `anchor_metrics.py`, `experiments/anchor_selection.py`, `tests/test_anchors.py` |
| Luna Wang (xw3119) | Linear-attention variant | 3.7 | `moe_sdf/linear_attention.py`, `benchmark_linear.py`, `tests/test_linear_attention.py`, `docs/PartC.md` |
| Carrie Zhao (sz3436) | Experiments, evaluation and baseline comparison | 4-6 | `moe_sdf/datasets.py`, `baseline.py`, `evaluate.py`, `experiments/` (all other scripts), `colab_*.ipynb`, `tests/test_part_d.py`, `tests/test_evaluate.py` |

The four parts were developed separately and merged into this repository by Carrie Zhao,
so all commits are under her account; the table above, not the commit history, shows who
wrote each part. Small changes to `train.py` were made when the experiments were connected
to the base model.

## Reproducing the report

| Report | How |
|---|---|
| Table 4 (anchor selection, synthetic shapes) | `python -m experiments.anchor_selection --stage geometry/train/sigma/summary`; K=1024: cell 13 of `colab_drive_run.ipynb` |
| Torus pilot table (Sec. 3.7) | `python benchmark_linear.py` |
| Tuning, Tables 5-6, Fig. 1, Tables 7-8, normals study | `colab_drive_run.ipynb` cells 1-12 (Colab, T4 GPU; data and results are kept in Google Drive and every step resumes) |
| ShapeNet download and preprocessing | `colab_shapenet_prep.ipynb`, `experiments/fetch_shapenet.py`, `experiments/prepare_data.py` |
| Paired Wilcoxon tests | `python -m experiments.analyze_main --csv <results.csv>` |
| Fig. 1 | data in `results/ksweep/summary.md`; `experiments/plot_ksweep.py` draws a standalone version |

Summaries of every experiment are in `results/*/summary.md` (see `results/README.md`).
Datasets are not redistributed: Thingi10K is downloaded with `experiments/fetch_thingi10k.py`
(the seeded selection is reproduced exactly), ShapeNetCore v2 requires a license and is
fetched from Hugging Face with `experiments/fetch_shapenet.py` (needs an `HF_TOKEN`).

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

## Base model (report Secs. 3.1-3.5)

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

## Anchor selection (report Sec. 3.6)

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

## Linear attention (report Sec. 3.7)

`moe_sdf/linear_attention.py` (`LinearMoESDF`), `tests/test_linear_attention.py`, `benchmark_linear.py`;
notes in `docs/PartC.md`, torus pilot results in `results/linear_attention/torus_pilot.csv`.

## Experiments, evaluation and baseline comparison (report Sec. 4)

| Report | Code |
|---|---|
| Datasets, preprocessing (normalization, cleaning, inside/outside test, outward normals) | `moe_sdf/datasets.py`, `experiments/prepare_data.py` |
| Regular SDF baseline f(x) = MLP(x), parameter- and compute-matched | `moe_sdf/baseline.py` |
| Chamfer, F-score, IoU, normal consistency, SDF error, latency | `moe_sdf/evaluate.py` |
| Main comparison, ablations (Table 5), K sweep, linear attention | `experiments/main_comparison.py` |

All models (MoE, the shared-basis linear-attention model, MLP baseline) go through the same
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
often flipped), which the first-order experts and the curvature estimate rely on.
Shapes whose sign fails a sanity check are skipped and listed in `index.csv`.

**2. Run** (one CSV row per shape x variant x K x seed in `results/main_comparison/results.csv`; resumable):

```bash
python -m experiments.main_comparison --data data/builtin --variants moe mlp_param --K 64 --steps 200 --res 64 --seeds 0
python -m experiments.main_comparison --data data/shapenet data/thingi10k --variants main --K 256
python -m experiments.main_comparison --data data/shapenet --variants ablations --max-shapes 10
python -m experiments.main_comparison --data data/shapenet --variants moe linear --K 64 128 256 512 1024
python -m experiments.main_comparison --stage summary
```

Variant groups: `main` = MoE, parameter-matched MLP, compute-matched MLP, linear-attention variant
(exact shared-basis model plus cached linear attention for each `--linear-m`);
`ablations` = one switch of Table 2 at a time. `python -m experiments.main_comparison --help` lists all.
The default MoE uses the recommendation of Sec. 3.6: FPS anchors with sigma_j initialized from
the anchor spacing (the plain `python -m moe_sdf.train` CLI uses a constant sigma instead).

Cost: about 0.4 s/step at K=256 on Apple MPS, so a 2000-step run takes ~13 min;
plan the number of shapes x variants x seeds accordingly, and use a CUDA GPU for K=1024.
