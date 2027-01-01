"""Shift / patient detectors on one trained model (R1's detector implementations).

Output scores (higher = more shifted): MSP (1 - max softmax), softmax entropy, energy
(-logsumexp), MC-dropout predictive entropy and mutual information (20 passes, fixed dropout
seed), Mahalanobis (shared covariance), kNN (k = 50, L2-normalised penultimate features) and
GDA density (class-conditional Gaussians). Feature-space detectors are fitted on TRAINING
beats only. Every probability matrix is checked to sum to one per beat.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .integrity import assert_probabilities
from .r1_resolver import ensure_snapshot_on_path

ensure_snapshot_on_path()


def softmax_rows(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax (axis=1). Never over the whole array."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"logits must be 2-D [n, classes], got shape {z.shape}")
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Scorer:
    def __init__(self, model, X_train, y_train, device, mc_samples: int = 20, batch: int = 1024,
                 knn_k: int = 50):
        from src.uncertainty.shift_detectors import (GDADensityDetector, KNNDetector,
                                                     MahalanobisDetector, extract_features)
        self.m, self.dev, self.T, self.bs = model, device, int(mc_samples), int(batch)
        self._extract = extract_features
        f = extract_features(model, X_train, device, batch_size=self.bs)["features"]
        self.fitted = {"mahalanobis": MahalanobisDetector().fit(f, y_train),
                       "knn": KNNDetector(k=min(knn_k, max(1, len(f) - 1))).fit(f, y_train),
                       "gda_density": GDADensityDetector().fit(f, y_train)}
        self.n_train = int(len(f))

    def scores(self, X) -> Dict[str, np.ndarray]:
        from scipy.special import logsumexp
        from src.uncertainty.mc_dropout import mc_dropout_predict
        if len(X) == 0:
            return {k: np.zeros(0) for k in ("msp", "softmax_entropy", "energy", "mc_entropy",
                                             "mc_mutual_info", "mahalanobis", "knn", "gda_density")}
        f = self._extract(self.m, X, self.dev, batch_size=self.bs)
        logits = f["logits"]
        p = softmax_rows(logits)
        assert_probabilities(p, "single-pass softmax")
        mc = mc_dropout_predict(self.m, X, self.dev, self.T, self.bs)
        assert_probabilities(mc["mean_probs"], "MC-dropout mean probabilities", atol=1e-3)
        s = {"msp": 1.0 - p.max(axis=1),
             "softmax_entropy": -(p * np.log(p + 1e-12)).sum(axis=1),
             "energy": -logsumexp(logits, axis=1),
             "mc_entropy": np.asarray(mc["predictive_entropy"], np.float64),
             "mc_mutual_info": np.asarray(mc["mutual_information"], np.float64)}
        for k, d in self.fitted.items():
            s[k] = np.asarray(d.score(f["features"]), np.float64)
        for k, v in s.items():
            if not np.isfinite(v).all():
                raise FloatingPointError(f"non-finite {k} scores")
        s["_probs"] = p
        return s
