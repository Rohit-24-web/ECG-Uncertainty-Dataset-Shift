"""Classification and calibration metrics with an explicit missing-class convention.

Class order is fixed: 0 N, 1 S, 2 V, 3 F (constants.CLASS_NAMES). Q beats never enter.

Missing-class convention (R2, fixed before any corrected result):
  * sensitivity of class c is undefined when c has no true beats; PPV is undefined when c is
    never predicted;
  * F1 of class c is 0 when c has true beats or predictions but no true positives, and
    UNDEFINED when c has neither true beats nor predictions;
  * macro-F1 averages the defined per-class F1 values ("present-or-predicted" convention).
R1's convention (absent class counted as F1 = 0, revision_r1/stats.py) is also reported as
macro_f1_r1conv so that corrected and original numbers can be compared.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

K = 4


def confusion(y, pred, k: int = K) -> np.ndarray:
    y, pred = np.asarray(y), np.asarray(pred)
    ok = (y >= 0) & (y < k) & (pred >= 0) & (pred < k)
    C = np.zeros((k, k), dtype=np.int64)
    np.add.at(C, (y[ok], pred[ok]), 1)
    return C


def cluster_confusions(y, pred, cluster_inv, n_clusters: int, k: int = K) -> np.ndarray:
    """[n_clusters, k, k] confusion matrices (rows = true class)."""
    y, pred, ci = np.asarray(y), np.asarray(pred), np.asarray(cluster_inv)
    ok = (y >= 0) & (y < k) & (pred >= 0) & (pred < k)
    C = np.zeros((n_clusters, k, k), dtype=np.int64)
    np.add.at(C, (ci[ok], y[ok], pred[ok]), 1)
    return C


def per_class_from_confusion(C: np.ndarray) -> Dict[str, np.ndarray]:
    """Vectorised over leading axes: C [..., k, k] -> se, ppv, f1 [..., k] with NaN where
    undefined (see module docstring)."""
    C = np.asarray(C, dtype=np.float64)
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    sup = C.sum(-1)
    prd = C.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.where(sup > 0, tp / np.where(sup > 0, sup, 1), np.nan)
        ppv = np.where(prd > 0, tp / np.where(prd > 0, prd, 1), np.nan)
        denom = sup + prd
        f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), np.nan)
    return {"se": se, "ppv": ppv, "f1": f1, "support": sup, "predicted": prd}


def macro_f1(C: np.ndarray) -> np.ndarray:
    f1 = per_class_from_confusion(C)["f1"]
    with np.errstate(invalid="ignore"):
        return np.nanmean(f1, axis=-1) if np.ndim(f1) > 1 else (
            float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan"))


def macro_f1_r1(C: np.ndarray) -> np.ndarray:
    """R1's convention: undefined per-class F1 counted as 0."""
    f1 = per_class_from_confusion(C)["f1"]
    return np.nan_to_num(f1, nan=0.0).mean(axis=-1)


def summary_from_confusion(C: np.ndarray, names=("N", "S", "V", "F")) -> Dict[str, float]:
    pc = per_class_from_confusion(C)
    tot = C.sum()
    d = {"n_beats": int(tot), "macro_f1": float(macro_f1(C)),
         "macro_f1_r1conv": float(macro_f1_r1(C)),
         "accuracy": float(np.trace(C) / tot) if tot else float("nan"),
         "balanced_accuracy": float(np.nanmean(pc["se"])) if np.isfinite(pc["se"]).any() else float("nan")}
    for i, c in enumerate(names):
        d[f"Se_{c}"], d[f"PPV_{c}"], d[f"F1_{c}"] = float(pc["se"][i]), float(pc["ppv"][i]), float(pc["f1"][i])
        d[f"n_{c}"] = int(pc["support"][i])
    return d


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 confidence (equal-width bins)."""
    probs, y = np.asarray(probs, dtype=np.float64), np.asarray(y)
    if len(y) == 0:
        return float("nan")
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUROC, ties counted 1/2. P(score_pos > score_neg)."""
    from scipy.stats import rankdata
    neg, pos = np.asarray(neg, dtype=np.float64), np.asarray(pos, dtype=np.float64)
    n0, n1 = len(neg), len(pos)
    if n0 == 0 or n1 == 0:
        return float("nan")
    r = rankdata(np.r_[neg, pos])
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def uncertainty_metrics(probs, y, unc) -> Dict[str, float]:
    """Error-detection AUROC of an uncertainty score and accuracy at 90 % coverage."""
    probs, y, unc = np.asarray(probs), np.asarray(y), np.asarray(unc, dtype=np.float64)
    correct = probs.argmax(1) == y
    out = {"error_detection_auroc": float("nan"), "acc_at_cov90": float("nan")}
    if 0 < correct.sum() < len(correct):
        out["error_detection_auroc"] = auroc(unc[correct], unc[~correct])
    k = int(round(0.9 * len(y)))
    if k:
        order = np.argsort(unc, kind="stable")
        out["acc_at_cov90"] = float(correct[order[:k]].mean())
    return out
