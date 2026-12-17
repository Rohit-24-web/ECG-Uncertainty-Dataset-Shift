"""SNGP for 1-D ECG networks (Liu et al., NeurIPS 2020) -- Reviewer 1, comment 1.

Two changes to a residual backbone:
  1. spectral normalisation on convolutions, so feature distances are preserved
     (bi-Lipschitz-style constraint that keeps OOD inputs from collapsing onto
     in-distribution features);
  2. a random-Fourier-feature Gaussian-process output layer whose Laplace
     precision is accumulated over the final training epoch, giving a
     distance-aware predictive variance.

Unlike the post-hoc detectors this requires retraining (TO BE RUN).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .architectures import ResNet1D


def apply_spectral_norm(module: nn.Module, n_power_iterations: int = 1) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, nn.Conv1d):
            setattr(module, name, nn.utils.parametrizations.spectral_norm(
                child, n_power_iterations=n_power_iterations))
        else:
            apply_spectral_norm(child, n_power_iterations)
    return module


class RFFGPHead(nn.Module):
    """Random-Fourier-feature GP output layer with Laplace-approximated covariance."""

    def __init__(self, in_dim: int, num_classes: int, n_rff: int = 1024,
                 lengthscale: float = 2.0, ridge: float = 1.0, momentum: float = 0.999):
        super().__init__()
        self.register_buffer("W", torch.randn(n_rff, in_dim) / lengthscale)
        self.register_buffer("b", torch.rand(n_rff) * 2 * math.pi)
        self.beta = nn.Linear(n_rff, num_classes, bias=False)
        self.register_buffer("precision", ridge * torch.eye(n_rff))
        self.register_buffer("cov", torch.eye(n_rff) / ridge)
        self.n_rff, self.ridge, self.momentum = n_rff, ridge, momentum
        self.accumulate = False

    def _phi(self, h: torch.Tensor) -> torch.Tensor:
        return math.sqrt(2.0 / self.n_rff) * torch.cos(F.linear(h, self.W, self.b))

    def reset_precision(self) -> None:
        self.precision.copy_(self.ridge * torch.eye(self.n_rff, device=self.precision.device))

    def finalize(self) -> None:
        """Invert the accumulated precision once training has finished."""
        self.cov.copy_(torch.linalg.inv(self.precision))

    def forward(self, h: torch.Tensor):
        phi = self._phi(h)
        logits = self.beta(phi)
        if self.training and self.accumulate:
            with torch.no_grad():
                p = torch.softmax(logits, dim=1)
                w = (p * (1 - p)).max(dim=1).values          # per-sample GGN weight
                self.precision += (phi * w[:, None]).T @ phi
        var = (phi @ self.cov * phi).sum(dim=1)              # predictive variance
        return logits, var


class SNGPResNet1D(nn.Module):
    """ResNet1D backbone + spectral norm + RFF-GP head. forward() returns logits only,
    so it drops into the existing Trainer; use predict_with_variance() for scores."""

    def __init__(self, num_classes: int = 5, channels=(32, 64, 128), dropout: float = 0.0,
                 **gp_kwargs):
        super().__init__()
        base = ResNet1D(num_classes=num_classes, channels=channels, dropout=dropout)
        self.stem, self.blocks = base.stem, base.blocks
        apply_spectral_norm(self.stem)
        apply_spectral_norm(self.blocks)
        self.gp = RFFGPHead(channels[-1], num_classes, **gp_kwargs)
        self.fc = self.gp.beta                         # keeps feature-hook compatibility

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return F.adaptive_avg_pool1d(self.blocks(self.stem(x)), 1).flatten(1)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        return self.gp(self.features(x))[0]

    @torch.no_grad()
    def predict_with_variance(self, x: torch.Tensor, mean_field_factor: float = math.pi / 8):
        logits, var = self.gp(self.features(x))
        adjusted = logits / torch.sqrt(1.0 + mean_field_factor * var)[:, None]
        return torch.softmax(adjusted, dim=1), var


# --------------------------------------------------------------------------- #
# Laplace covariance at the trained (MAP) weights, and batched prediction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def fit_covariance(model: "SNGPResNet1D", X, device, batch_size: int = 512) -> None:
    """Exact Laplace precision over the training set at the selected checkpoint:
        P = ridge * I + sum_i  p_i(1 - p_i) phi_i phi_i^T
    (Liu et al. 2020, eq. 9, with the max-class GGN weight). Computed once after
    early stopping instead of during "the last epoch", because with early stopping
    the epoch that is kept is not the last one that ran."""
    import numpy as np
    model.eval()
    gp = model.gp
    gp.reset_precision()
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32)).to(device)
        phi = gp._phi(model.features(xb).float())
        p = torch.softmax(gp.beta(phi), dim=1)
        w = (p * (1 - p)).max(dim=1).values
        gp.precision += (phi * w[:, None]).T @ phi
    gp.precision.copy_(0.5 * (gp.precision + gp.precision.T))
    gp.cov.copy_(torch.linalg.inv(gp.precision.double()).float())


@torch.no_grad()
def sngp_predict(model: "SNGPResNet1D", X, device, batch_size: int = 512,
                 mean_field_factor: float = math.pi / 8):
    """Mean-field probabilities and GP predictive variance for every row of X."""
    import numpy as np
    model.eval()
    P, V = [], []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32)).to(device)
        p, v = model.predict_with_variance(xb, mean_field_factor)
        P.append(p.float().cpu()); V.append(v.float().cpu())
    return torch.cat(P).numpy(), torch.cat(V).numpy()
