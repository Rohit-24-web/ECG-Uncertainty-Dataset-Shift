"""Monte Carlo Dropout inference and uncertainty decomposition.

Batched over BOTH samples and data: peak memory is one batch x one forward pass,
so a T4 handles the full test set regardless of size.

Uncertainty scores implemented:
  predictive_entropy  H[E_t p(y|x,w_t)]      - total uncertainty
  mutual_information  H[E p] - E[H p]        - epistemic (model) uncertainty
  predictive_variance sum_c Var_t p_c        - variance of the predictive posterior
  variation_ratio     1 - mode_count / T     - disagreement among MC passes
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn


def _entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -np.sum(p * np.log(p + eps), axis=-1)


@torch.no_grad()
def mc_dropout_predict(model: nn.Module, X: np.ndarray, device: torch.device,
                       mc_samples: int = 20, batch_size: int = 512,
                       return_all_passes: bool = False,
                       seed: Optional[int] = 1234) -> Dict[str, np.ndarray]:
    """Run `mc_samples` stochastic forward passes in batches.

    model.eval() is used so BatchNorm uses running statistics; dropout is forced
    on via the model's `mc=True` flag. This is the correct MC-Dropout setup.

    `seed` fixes the dropout masks so that re-running inference on the same
    checkpoint reproduces the same scores exactly. Without it, two analyses of
    the same model (e.g. the main OOD table and the class-matched sweep) draw
    different masks and disagree in the third/fourth decimal. The global RNG
    state is restored afterwards, so training reproducibility is unaffected.
    Pass seed=None to restore the old (unseeded) behaviour.
    """
    if seed is not None:
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            return mc_dropout_predict(model, X, device, mc_samples, batch_size,
                                      return_all_passes, seed=None)
    model.eval()
    n = len(X)
    mean_probs = np.zeros((n, _n_classes(model)), dtype=np.float64)
    sq_probs = np.zeros_like(mean_probs)
    mode_counts = np.zeros((n, mean_probs.shape[1]), dtype=np.int32)
    exp_entropy = np.zeros(n, dtype=np.float64)
    all_passes = [] if return_all_passes else None

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size],
                                                   dtype=np.float32)).to(device)
        probs_t = []
        for _ in range(mc_samples):
            logits = model(xb, mc=True)
            probs_t.append(torch.softmax(logits.float(), dim=1))
        P = torch.stack(probs_t)                       # [T, b, C]
        Pn = P.cpu().numpy().astype(np.float64)
        sl = slice(i, i + Pn.shape[1])
        mean_probs[sl] = Pn.mean(axis=0)
        sq_probs[sl] = (Pn ** 2).mean(axis=0)
        exp_entropy[sl] = _entropy(Pn).mean(axis=0)
        preds_t = Pn.argmax(axis=2)                    # [T, b]
        for c in range(mean_probs.shape[1]):
            mode_counts[sl, c] = (preds_t == c).sum(axis=0)
        if return_all_passes:
            all_passes.append(Pn)

    var = np.clip(sq_probs - mean_probs ** 2, 0.0, None)
    total_entropy = _entropy(mean_probs)
    out = {
        "mean_probs": mean_probs.astype(np.float32),
        "predictions": mean_probs.argmax(axis=1).astype(np.int64),
        "confidence": mean_probs.max(axis=1).astype(np.float32),
        "predictive_entropy": total_entropy.astype(np.float32),
        "expected_entropy": exp_entropy.astype(np.float32),
        "mutual_information": (total_entropy - exp_entropy).astype(np.float32),
        "predictive_variance": var.sum(axis=1).astype(np.float32),
        "variation_ratio": (1.0 - mode_counts.max(axis=1) / mc_samples).astype(np.float32),
        "mc_samples": mc_samples,
    }
    if return_all_passes:
        out["all_passes"] = np.concatenate(all_passes, axis=1)
    return out


def _n_classes(model: nn.Module) -> int:
    for m in reversed(list(model.modules())):
        if isinstance(m, nn.Linear):
            return m.out_features
    raise ValueError("Could not infer number of classes from model.")


def deterministic_uncertainty(probs: np.ndarray) -> Dict[str, np.ndarray]:
    """Single-pass (softmax) uncertainty, for the no-MC-Dropout ablation arm."""
    return {
        "mean_probs": probs.astype(np.float32),
        "predictions": probs.argmax(axis=1).astype(np.int64),
        "confidence": probs.max(axis=1).astype(np.float32),
        "predictive_entropy": _entropy(probs).astype(np.float32),
        "mutual_information": np.zeros(len(probs), dtype=np.float32),
        "predictive_variance": np.zeros(len(probs), dtype=np.float32),
        "variation_ratio": (1.0 - probs.max(axis=1)).astype(np.float32),
        "mc_samples": 1,
    }


def get_score(unc: Dict[str, np.ndarray], name: str) -> np.ndarray:
    if name not in unc:
        raise KeyError(f"Unknown uncertainty score {name!r}. Available: "
                       f"{[k for k in unc if k.endswith(('entropy','variance','ratio','information'))]}")
    return np.asarray(unc[name], dtype=np.float64)
