"""Evaluation metrics. Accuracy is reported but never used for model selection."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           num_classes: int,
                           class_names: Optional[List[str]] = None) -> Dict:
    labels = list(range(num_classes))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    names = class_names or [str(i) for i in labels]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": {names[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                 "f1": float(f[i]), "support": int(s[i])}
                      for i in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def macro_auroc(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> Optional[float]:
    """One-vs-rest macro AUROC; None when a class is absent from y_true."""
    present = np.unique(y_true)
    if len(present) < num_classes:
        return None
    try:
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        return None


def per_class_table(metrics: Dict, class_names: List[str]) -> "np.ndarray":
    import pandas as pd
    rows = [{"class": c, **metrics["per_class"][c]} for c in class_names]
    return pd.DataFrame(rows)


def aggregate_over_seeds(results: List[Dict], keys: List[str]) -> Dict:
    """mean / std / 95% CI (t-based) across seeds, for the multi-seed tables."""
    from scipy import stats
    out = {}
    for k in keys:
        vals = np.asarray([r[k] for r in results if k in r and r[k] is not None],
                          dtype=float)
        if vals.size == 0:
            continue
        m, sd, n = float(vals.mean()), float(vals.std(ddof=1)) if vals.size > 1 else 0.0, vals.size
        if n > 1:
            half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
        else:
            half = float("nan")
        out[k] = {"mean": m, "std": sd, "n": int(n),
                  "ci95_low": m - half, "ci95_high": m + half,
                  "values": vals.tolist()}
    return out
