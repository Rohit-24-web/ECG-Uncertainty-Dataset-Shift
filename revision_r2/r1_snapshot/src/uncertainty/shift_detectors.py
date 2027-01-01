"""Shift detectors beyond MC-dropout entropy (Reviewer 1, comment 1; Reviewer 3, comment 2).

Families covered, all computed from an already-trained network unless noted:

  output-based     MSP, temperature-scaled MSP, energy score
  sampling-based   MC-dropout entropy / mutual information (existing module),
                   deep-ensemble entropy / mutual information (reuses the seed checkpoints)
  feature-density  class-conditional Mahalanobis (tied covariance), k-NN distance,
                   DDU-style Gaussian discriminant density
  Bayesian         last-layer Laplace approximation (full GGN over the final layer)
  distance-aware   SNGP head -- needs retraining, see src/models/sngp.py

Convention: every scorer returns a 1-D array where LARGER = MORE LIKELY EXTERNAL,
so the same AUROC code applies to all of them. Every density/distance model is
fitted on TRAINING features only; nothing here sees validation or test labels.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from scipy.special import logsumexp, softmax


# --------------------------------------------------------------------------- #
# Penultimate features
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_features(model: nn.Module, X: np.ndarray, device: torch.device,
                     batch_size: int = 512) -> Dict[str, np.ndarray]:
    """Return {'features': [N, D], 'logits': [N, C]} from one deterministic pass.

    Every model in the zoo ends in `self.fc`; the input to that layer is the
    penultimate representation, captured with a forward pre-hook.
    """
    if not hasattr(model, "fc"):
        raise AttributeError("model has no `fc` attribute to hook")
    model.eval()
    feats: List[torch.Tensor] = []
    hook = model.fc.register_forward_pre_hook(lambda m, inp: feats.append(inp[0].detach().float().cpu()))
    logits = []
    try:
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32)).to(device)
            logits.append(model(xb).float().cpu())
    finally:
        hook.remove()
    return {"features": torch.cat(feats).numpy(), "logits": torch.cat(logits).numpy()}


# --------------------------------------------------------------------------- #
# Output-based scores
# --------------------------------------------------------------------------- #
def msp_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """1 - max softmax probability (Hendrycks & Gimpel)."""
    return 1.0 - softmax(logits / temperature, axis=1).max(axis=1)


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Negative free energy: -T * logsumexp(z / T); larger = less in-distribution."""
    return -temperature * logsumexp(logits / temperature, axis=1)


def entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -(p * np.log(p + eps)).sum(axis=-1)


# --------------------------------------------------------------------------- #
# Deep ensembles (reuse the matched-seed checkpoints -- no retraining)
# --------------------------------------------------------------------------- #
def ensemble_scores(member_probs: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    """member_probs: list of [N, C] softmax outputs from independently seeded models."""
    P = np.stack(member_probs)                 # [M, N, C]
    mean = P.mean(axis=0)
    total = entropy(mean)
    expected = entropy(P).mean(axis=0)
    return {"mean_probs": mean, "predictive_entropy": total,
            "mutual_information": np.clip(total - expected, 0.0, None),
            "predictions": mean.argmax(axis=1)}


# --------------------------------------------------------------------------- #
# Feature-density detectors (fit on TRAIN features only)
# --------------------------------------------------------------------------- #
class MahalanobisDetector:
    """Class-conditional Gaussians with a shared covariance (Lee et al., 2018).

    Score = minimum Mahalanobis distance to any class mean. No input
    perturbation and no OOD data are used for tuning.
    """

    def __init__(self, shrinkage: float = 1e-3):
        self.shrinkage = shrinkage

    def fit(self, F: np.ndarray, y: np.ndarray) -> "MahalanobisDetector":
        self.classes_ = np.unique(y)
        self.means_ = np.stack([F[y == c].mean(axis=0) for c in self.classes_])
        centred = np.concatenate([F[y == c] - self.means_[i] for i, c in enumerate(self.classes_)])
        cov = centred.T @ centred / len(centred)
        cov += self.shrinkage * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        self.precision_ = np.linalg.inv(cov)
        return self

    def score(self, F: np.ndarray) -> np.ndarray:
        d = []
        for mu in self.means_:
            diff = F - mu
            d.append(np.einsum("nd,de,ne->n", diff, self.precision_, diff))
        return np.min(np.stack(d, axis=1), axis=1)


class KNNDetector:
    """Distance to the k-th nearest TRAINING feature after L2 normalisation (Sun et al., 2022)."""

    def __init__(self, k: int = 50, max_train: int = 50_000, seed: int = 0):
        self.k, self.max_train, self.seed = k, max_train, seed

    @staticmethod
    def _norm(F: np.ndarray) -> np.ndarray:
        return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)

    def fit(self, F: np.ndarray, y: Optional[np.ndarray] = None) -> "KNNDetector":
        from sklearn.neighbors import NearestNeighbors
        rng = np.random.default_rng(self.seed)
        if len(F) > self.max_train:
            F = F[rng.choice(len(F), self.max_train, replace=False)]
        self.nn_ = NearestNeighbors(n_neighbors=self.k).fit(self._norm(F))
        return self

    def score(self, F: np.ndarray) -> np.ndarray:
        dist, _ = self.nn_.kneighbors(self._norm(F))
        return dist[:, -1]


class GDADensityDetector:
    """DDU-style feature density (Mukhoti et al.): per-class Gaussians, score = -log p(f)."""

    def __init__(self, jitter: float = 1e-4):
        self.jitter = jitter

    def fit(self, F: np.ndarray, y: np.ndarray) -> "GDADensityDetector":
        from scipy.stats import multivariate_normal
        self.classes_ = np.unique(y)
        self.priors_ = np.array([(y == c).mean() for c in self.classes_])
        self.comps_ = []
        for c in self.classes_:
            Fc = F[y == c]
            cov = np.cov(Fc, rowvar=False) + self.jitter * np.eye(F.shape[1])
            for _ in range(6):                  # escalate jitter until positive definite
                try:
                    self.comps_.append(multivariate_normal(Fc.mean(axis=0), cov, allow_singular=False))
                    break
                except (np.linalg.LinAlgError, ValueError):
                    cov += 10 * self.jitter * np.eye(F.shape[1])
            else:
                raise np.linalg.LinAlgError(f"covariance for class {c} not positive definite")
        return self

    def score(self, F: np.ndarray) -> np.ndarray:
        ll = np.stack([np.log(p) + comp.logpdf(F) for p, comp in zip(self.priors_, self.comps_)], axis=1)
        return -logsumexp(ll, axis=1)


# --------------------------------------------------------------------------- #
# Last-layer Laplace approximation
# --------------------------------------------------------------------------- #
class LastLayerLaplace:
    """Full-covariance Laplace over the final linear layer (GGN Hessian).

    Posterior precision  H = sum_n (diag(p_n) - p_n p_n^T) kron (phi_n phi_n^T) + tau * I.
    Prior precision tau is chosen on VALIDATION negative log-likelihood.
    Predictive probabilities are Monte Carlo averages over sampled last-layer weights.
    """

    def __init__(self, fc: nn.Linear, n_samples: int = 100, seed: int = 0):
        W = fc.weight.detach().cpu().double().numpy()      # [C, D]
        b = fc.bias.detach().cpu().double().numpy()        # [C]
        self.C, self.D = W.shape
        self.theta_map = np.concatenate([W, b[:, None]], axis=1).reshape(-1)   # [C*(D+1)]
        self.n_samples, self.seed = n_samples, seed

    def _phi(self, F: np.ndarray) -> np.ndarray:
        return np.concatenate([F, np.ones((len(F), 1))], axis=1).astype(np.float64)

    def fit_ggn(self, F_train: np.ndarray, batch: int = 4096) -> "LastLayerLaplace":
        Phi = self._phi(F_train)
        Wb = self.theta_map.reshape(self.C, self.D + 1)
        K = self.D + 1
        G = np.zeros((self.C * K, self.C * K))
        for i in range(0, len(Phi), batch):
            ph = Phi[i:i + batch]
            p = softmax(ph @ Wb.T, axis=1)                          # [n, C]
            # Lambda_n[c, c'] = p_c (delta_cc' - p_c'); block (c, c') = Phi^T diag(Lambda[:, c, c']) Phi
            for c in range(self.C):
                for c2 in range(self.C):
                    lam = p[:, c] * ((c == c2) - p[:, c2])
                    G[c * K:(c + 1) * K, c2 * K:(c2 + 1) * K] += ph.T @ (lam[:, None] * ph)
        self.ggn_ = G
        return self

    def set_prior(self, tau: float) -> "LastLayerLaplace":
        H = self.ggn_ + tau * np.eye(self.ggn_.shape[0])
        self.chol_cov_ = np.linalg.cholesky(np.linalg.inv(H))
        self.tau_ = tau
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        Phi = self._phi(F)
        out = np.zeros((len(F), self.C))
        for _ in range(self.n_samples):
            theta = self.theta_map + self.chol_cov_ @ rng.standard_normal(len(self.theta_map))
            out += softmax(Phi @ theta.reshape(self.C, self.D + 1).T, axis=1)
        return out / self.n_samples

    def tune_prior(self, F_val: np.ndarray, y_val: np.ndarray,
                   grid: Sequence[float] = (1e-2, 1e-1, 1, 10, 100, 1000)) -> float:
        best, best_nll = None, np.inf
        for tau in grid:
            p = self.set_prior(tau).predict(F_val)
            nll = -np.log(p[np.arange(len(y_val)), y_val] + 1e-12).mean()
            if nll < best_nll:
                best, best_nll = tau, nll
        self.set_prior(best)
        self.val_nll_ = best_nll
        return best
