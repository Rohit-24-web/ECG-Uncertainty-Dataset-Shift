"""Shift scores for the revision models, with record-level bootstrap intervals.

Used for the harmonised preprocessing ablation and the "shift ladder" (Reviewer 1,
comments 2, 4 and 8): every comparison below uses ONE pipeline for both sides unless the
pipeline itself is the factor being tested, and the reference set is always unseen
DS-2 patients, never a familiar same-patient test set.

Detectors: MSP, softmax entropy, energy, MC-dropout entropy and mutual information
(20 passes), Mahalanobis (shared covariance, class means), kNN (k = 50, normalised
penultimate features), GDA density (class-conditional Gaussians). Feature-space detectors
are fitted on the TRAINING beats of the model being scored.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from src.uncertainty.mc_dropout import mc_dropout_predict
from src.uncertainty.shift_detectors import (GDADensityDetector, KNNDetector, MahalanobisDetector,
                                             energy_score, entropy, extract_features, msp_score)
from src.uncertainty.stratified_auroc import cluster_bootstrap_auroc, pairwise_auroc


class Scorer:
    def __init__(self, model, X_train, y_train, device, mc_samples: int = 20, batch: int = 512):
        self.m, self.dev, self.T, self.bs = model, device, mc_samples, batch
        f = extract_features(model, X_train, device)["features"]
        self.fitted = {"mahalanobis": MahalanobisDetector().fit(f, y_train),
                       "knn": KNNDetector(k=50).fit(f, y_train),
                       "gda_density": GDADensityDetector().fit(f, y_train)}

    @torch.no_grad()
    def scores(self, X) -> Dict[str, np.ndarray]:
        f = extract_features(self.m, X, self.dev)
        logits = f["logits"]
        p = torch.softmax(torch.tensor(logits), 1).numpy()
        mc = mc_dropout_predict(self.m, X, self.dev, self.T, self.bs)
        s = {"msp": msp_score(logits), "energy": energy_score(logits),
             "softmax_entropy": entropy(p), "mc_entropy": mc["predictive_entropy"],
             "mc_mutual_info": mc["mutual_information"]}
        for k, d in self.fitted.items():
            s[k] = d.score(f["features"])
        return s


def detection_rows(ref_scores, ref_rec, ext_scores, ext_rec, n_boot: int = 1000) -> list:
    rows = []
    for det in ref_scores:
        cb = cluster_bootstrap_auroc(ref_scores[det], ref_rec, ext_scores[det], ext_rec,
                                     n_boot=n_boot)
        rows.append({"detector": det,
                     "auroc": float(pairwise_auroc(ref_scores[det], ext_scores[det])),
                     "ci_low": cb["ci_low"], "ci_high": cb["ci_high"]})
    return rows
