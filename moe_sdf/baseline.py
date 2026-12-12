"""Part (d): the regular SDF network used as the baseline, f(x) = MLP(x).

The baseline is trained with exactly the same data, loss (Eqs. 11-14) and
optimizer as the MoE-SDF, through `train.train(..., model=MLPSDF(...))`.

Two matched versions are compared (report Sec. 4):
  * parameter-matched: same number of learnable parameters as the MoE model;
  * compute-matched:   same number of multiply-adds per query point.
`width_for_params` and `width_for_macs` pick the hidden width for a given depth.
"""

import math

import torch
from torch import nn

from .config import ModelConfig
from .model import _activation


class MLPSDF(nn.Module):
    """Plain MLP SDF, R^3 -> R, with smooth activations (softplus, beta=100) as in IGR.

    geometric_init=True uses the initialization of Atzmon & Lipman (SAL), under which the
    untrained network approximates the SDF of a sphere of radius `init_radius` (positive
    outside, the sign convention of this repository). This makes the baseline a strong,
    standard one rather than a strawman.
    """

    def __init__(self, hidden: int = 256, layers: int = 8, activation: str = "softplus",
                 geometric_init: bool = True, init_radius: float = 0.5):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        dims = [3] + [hidden] * layers
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(hidden, 1)
        self.act = _activation(activation)
        if geometric_init:
            for lin in self.linears:
                nn.init.normal_(lin.weight, 0.0, math.sqrt(2.0) / math.sqrt(lin.out_features))
                nn.init.zeros_(lin.bias)
            nn.init.normal_(self.out.weight, math.sqrt(math.pi) / math.sqrt(hidden), 1e-6)
            nn.init.constant_(self.out.bias, -init_radius)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin in self.linears:
            x = self.act(lin(x))
        return self.out(x).squeeze(-1)


# ------------------------------------------------------------------ matching
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mlp_params(hidden: int, layers: int) -> int:
    """Parameters of MLPSDF(hidden, layers)."""
    return (3 * hidden + hidden) + (layers - 1) * (hidden * hidden + hidden) + (hidden + 1)


def mlp_macs(hidden: int, layers: int) -> int:
    """Multiply-adds per query point of MLPSDF(hidden, layers)."""
    return 3 * hidden + (layers - 1) * hidden * hidden + hidden


def _solve_width(cost, target: float, layers: int) -> int:
    """Smallest width h >= 4 with cost(h, layers) closest to target (cost is increasing in h)."""
    lo, hi = 4, 4
    while cost(hi, layers) < target:
        hi *= 2
    while hi - lo > 1:  # binary search for the crossing point
        mid = (lo + hi) // 2
        if cost(mid, layers) < target:
            lo = mid
        else:
            hi = mid
    return min((lo, hi), key=lambda h: abs(cost(h, layers) - target))


def width_for_params(target_params: int, layers: int = 8) -> int:
    return _solve_width(mlp_params, target_params, layers)


def width_for_macs(target_macs: int, layers: int = 8) -> int:
    return _solve_width(mlp_macs, target_macs, layers)


def _mlp_macs(in_dim, hidden, out_dim, layers):
    return in_dim * hidden + (layers - 1) * hidden * hidden + hidden * out_dim


def moe_query_macs(cfg: ModelConfig, K: int) -> int:
    """Approximate multiply-adds per query of the exact MoE-SDF (Algorithm 1).

    Counts q_phi, the K logits, the K residual evaluations and the K tangent planes.
    Keys (free or tied) do not depend on x and are counted as precomputed.
    """
    query = _mlp_macs(3, cfg.hidden, cfg.d, cfg.query_layers)
    logits = K * (cfg.d + 4)  # q^T k_j plus the distance penalty
    res_in = 3 + cfg.ctx_dim if cfg.residual == "shared" else 3
    residual = K * _mlp_macs(res_in, cfg.res_hidden, 1, cfg.res_layers)
    planes = K * 6  # x - p_j and n_j^T (x - p_j)
    return query + logits + residual + planes


def matched_baselines(moe_model: nn.Module, cfg: ModelConfig, K: int, layers: int = 8) -> dict:
    """Widths of the parameter- and compute-matched baselines for a given MoE model."""
    target_p = count_params(moe_model)
    target_c = moe_query_macs(cfg, K)
    return {
        "params_target": target_p,
        "macs_target": target_c,
        "param_matched_width": width_for_params(target_p, layers),
        "compute_matched_width": width_for_macs(target_c, layers),
        "layers": layers,
    }


__all__ = ["MLPSDF", "count_params", "mlp_params", "mlp_macs", "width_for_params", "width_for_macs",
           "moe_query_macs", "matched_baselines"]
