"""Part C. Train with exact shared-basis attention, then build a frozen query cache."""
import math
import torch
from torch import nn
from .model import MoESDF, mlp


class LinearMoESDF(MoESDF):
    def __init__(self, p, n, cfg, rank=16, sigma_init=None):
        if cfg.modulation not in ("gaussian_shared", "gaussian_per_expert"):
            raise ValueError("Gaussian modulation required")
        super().__init__(p, n, cfg, sigma_init)
        del self.res_net
        if self.key_net is None:
            self.ctx = None
        self.basis = mlp(3, cfg.res_hidden, rank, cfg.res_layers, cfg.activation)
        self.alpha = nn.Parameter(torch.zeros(self.K, rank))

    def values(self):
        return torch.cat((self.n, -(self.p*self.n).sum(1, keepdim=True), self.alpha), 1)

    def features(self, x):
        return torch.cat((x, torch.ones_like(x[:, :1]), self.basis(x)), 1)

    def forward(self, x, return_parts=False):
        q, k = self.augmented_qk(x)
        a = (q @ k.T).softmax(1)
        v, b = self.values(), self.features(x)
        y = ((a @ v)*b).sum(1)
        if return_parts:
            return y, dict(attention=a, ell=b[:, :4] @ v[:, :4].T,
                           residual=b[:, 4:] @ self.alpha.T)
        return y

    def query_vector(self, x, scale):
        q = torch.cat((self.query(x)/self.tau, x/scale), 1)
        if self.cfg.modulation == "gaussian_per_expert":
            q = torch.cat((q, x.square().sum(1, keepdim=True)/scale.square()), 1)
        return q

    def key_vectors(self):
        inv = self.penalty.sigma().reshape(-1, 1).expand(self.K, 1).pow(-2)
        scale = inv.mean().rsqrt()
        k = torch.cat((self.keys(), self.p*inv*scale), 1)
        if self.cfg.modulation == "gaussian_per_expert":
            k = torch.cat((k, -0.5*(inv*scale.square()-1)), 1)
        bias = -0.5*self.p.square().sum(1)*inv[:, 0]
        return k, bias, scale

    @torch.no_grad()
    def prepare(self, m=128, seed=0):
        """Rebuild after any parameter/device/dtype change. No persistent hidden cache."""
        if self.training or m < 1:
            raise ValueError("Call eval() and use positive m")
        k, bias, scale = self.key_vectors()
        w = torch.randn(m, k.size(1), generator=torch.Generator().manual_seed(seed)).to(k)
        logits = k @ w.T + (bias - k.square().sum(1)/2)[:, None]
        return scale, w, logits.logsumexp(0), logits.softmax(0).T @ self.values()

    def predict_cached(self, x, cache):
        if self.training:
            raise ValueError("Cache is for evaluation only")
        scale, w, log_mass, means = cache
        weights = (self.query_vector(x, scale) @ w.T + log_mass).softmax(1)
        return ((weights @ means)*self.features(x)).sum(1)
