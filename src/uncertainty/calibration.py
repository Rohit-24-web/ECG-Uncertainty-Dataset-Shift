"""Calibration analysis: ECE, MCE, Brier score, reliability curves, temperature scaling.

Temperature is fit on VALIDATION logits only and then frozen. The fitted value is
saved with the results so the reader can verify the test set was not involved.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray,
                               n_bins: int = 15) -> Dict:
    """Equal-width binning ECE (Guo et al., 2017), plus MCE and the bin table."""
    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce, n = 0.0, 0.0, len(conf)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(m.sum())
        if cnt == 0:
            bins.append({"bin_lower": lo, "bin_upper": hi, "count": 0,
                         "avg_confidence": None, "accuracy": None, "gap": None})
            continue
        avg_conf, acc = float(conf[m].mean()), float(corr[m].mean())
        gap = abs(avg_conf - acc)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bins.append({"bin_lower": float(lo), "bin_upper": float(hi), "count": cnt,
                     "avg_confidence": avg_conf, "accuracy": acc, "gap": gap})
    return {"ece": float(ece), "mce": float(mce), "n_bins": n_bins, "bins": bins}


def brier_score(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> float:
    """Multi-class Brier score (mean squared error against one-hot targets)."""
    onehot = np.zeros((len(y_true), num_classes), dtype=np.float64)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((np.asarray(probs, dtype=np.float64) - onehot) ** 2, axis=1)))


def negative_log_likelihood(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(probs, dtype=np.float64)[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(p + eps)))


def calibration_report(probs: np.ndarray, y_true: np.ndarray, num_classes: int,
                       n_bins: int = 15) -> Dict:
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (preds == y_true).astype(np.float64)
    ece = expected_calibration_error(conf, correct, n_bins)
    return {
        "ece": ece["ece"], "mce": ece["mce"], "reliability_bins": ece["bins"],
        "brier": brier_score(probs, y_true, num_classes),
        "nll": negative_log_likelihood(probs, y_true),
        "mean_confidence": float(conf.mean()),
        "accuracy": float(correct.mean()),
        "overconfidence_gap": float(conf.mean() - correct.mean()),
    }


class TemperatureScaler:
    """Single-parameter temperature scaling. Fit on validation logits ONLY."""

    def __init__(self):
        self.temperature: Optional[float] = None
        self.fitted_on: Optional[str] = None

    def fit(self, val_logits: np.ndarray, val_y: np.ndarray,
            max_iter: int = 200, lr: float = 0.01) -> float:
        logits = torch.tensor(val_logits, dtype=torch.float64)
        y = torch.tensor(val_y, dtype=torch.long)
        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # T = exp(log_t)
        opt = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter)
        nll = torch.nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = nll(logits / torch.exp(log_t), y)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(torch.exp(log_t).detach().item())
        self.fitted_on = "validation"
        return self.temperature

    def transform(self, logits: np.ndarray) -> np.ndarray:
        if self.temperature is None:
            raise RuntimeError("TemperatureScaler.fit must be called (on validation) first.")
        z = np.asarray(logits, dtype=np.float64) / self.temperature
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    def to_dict(self) -> Dict:
        return {"temperature": self.temperature, "fitted_on": self.fitted_on,
                "note": "Fitted on validation logits only; frozen before test evaluation."}
