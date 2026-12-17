"""Uncertainty-aware rejection (selective classification).

Threshold discipline: `select_threshold` sees VALIDATION data only. The chosen
value is frozen into a `RejectionPolicy` and applied unchanged to the test set
and to the OOD set. `RejectionPolicy` records where it was fitted so a reviewer
can check the provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np

from ..evaluation.metrics import classification_metrics


@dataclass
class RejectionPolicy:
    threshold: float
    score_name: str
    target_selective_risk: float
    achieved_val_coverage: float
    achieved_val_risk: float
    fitted_on: str = "validation"

    def apply(self, scores: np.ndarray) -> np.ndarray:
        """True = ACCEPT, False = REJECT/UNCERTAIN."""
        return np.asarray(scores, dtype=np.float64) <= self.threshold

    def to_dict(self) -> Dict:
        return asdict(self)


def select_threshold(val_scores: np.ndarray, val_correct: np.ndarray,
                     target_selective_risk: float = 0.02,
                     score_name: str = "predictive_entropy") -> RejectionPolicy:
    """Lowest-uncertainty threshold giving the HIGHEST coverage whose selective
    risk on validation is still <= target. If no threshold reaches the target,
    return the one minimising risk and say so via achieved_val_risk.
    """
    s = np.asarray(val_scores, dtype=np.float64)
    c = np.asarray(val_correct, dtype=bool)
    order = np.argsort(s, kind="mergesort")
    s_sorted, c_sorted = s[order], c[order]
    cum_err = np.cumsum(~c_sorted)
    n = np.arange(1, len(s) + 1)
    risk = cum_err / n
    coverage = n / len(s)

    ok = np.where(risk <= target_selective_risk)[0]
    idx = int(ok[-1]) if ok.size else int(np.argmin(risk))
    return RejectionPolicy(
        threshold=float(s_sorted[idx]),
        score_name=score_name,
        target_selective_risk=float(target_selective_risk),
        achieved_val_coverage=float(coverage[idx]),
        achieved_val_risk=float(risk[idx]),
    )


def risk_coverage_curve(scores: np.ndarray, correct: np.ndarray,
                        n_points: int = 101) -> Dict[str, List[float]]:
    """Selective risk and accuracy as a function of coverage (full curve + AURC)."""
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    order = np.argsort(s, kind="mergesort")
    c_sorted = c[order]
    n = np.arange(1, len(s) + 1)
    risk = np.cumsum(~c_sorted) / n
    coverage = n / len(s)

    grid = np.linspace(1.0 / len(s), 1.0, n_points)
    idx = np.searchsorted(coverage, grid, side="left").clip(0, len(coverage) - 1)
    aurc = float(np.trapezoid(risk, coverage)) if hasattr(np, "trapezoid") \
        else float(np.trapz(risk, coverage))
    return {
        "coverage": coverage[idx].tolist(),
        "selective_risk": risk[idx].tolist(),
        "selective_accuracy": (1.0 - risk[idx]).tolist(),
        "aurc": aurc,
        "full_coverage_risk": float(risk[-1]),
    }


def evaluate_rejection(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray,
                       policy: RejectionPolicy, num_classes: int,
                       class_names: Optional[List[str]] = None) -> Dict:
    """Apply a frozen policy and report accepted/rejected behaviour."""
    accept = policy.apply(scores)
    correct = (y_pred == y_true)
    n = len(y_true)
    out = {
        "threshold": policy.threshold,
        "score_name": policy.score_name,
        "n_total": int(n),
        "n_accepted": int(accept.sum()),
        "n_rejected": int((~accept).sum()),
        "coverage": float(accept.mean()),
        "rejection_rate": float(1.0 - accept.mean()),
        "full_accuracy": float(correct.mean()),
        "full_macro_f1": classification_metrics(y_true, y_pred, num_classes,
                                                class_names)["macro_f1"],
    }
    if accept.sum() > 0:
        m = classification_metrics(y_true[accept], y_pred[accept], num_classes, class_names)
        out.update({
            "selective_accuracy": float(correct[accept].mean()),
            "selective_risk": float(1.0 - correct[accept].mean()),
            "selective_macro_f1": m["macro_f1"],
            "selective_balanced_accuracy": m["balanced_accuracy"],
        })
    else:
        out.update({"selective_accuracy": None, "selective_risk": None,
                    "selective_macro_f1": None, "selective_balanced_accuracy": None})

    if (~accept).sum() > 0:
        out["rejected_accuracy"] = float(correct[~accept].mean())
    else:
        out["rejected_accuracy"] = None

    # The hypothesis under test, stated as a signed quantity rather than asserted.
    if out["selective_accuracy"] is not None:
        out["accuracy_gain_from_rejection"] = out["selective_accuracy"] - out["full_accuracy"]
        out["hypothesis_supported"] = bool(out["accuracy_gain_from_rejection"] > 0)
    else:
        out["accuracy_gain_from_rejection"] = None
        out["hypothesis_supported"] = None
    return out


def accuracy_at_coverage_levels(scores: np.ndarray, correct: np.ndarray,
                                levels: Optional[List[float]] = None) -> Dict[str, float]:
    """Selective accuracy at fixed coverage levels (for Table 7)."""
    levels = levels or [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)[np.argsort(s, kind="mergesort")]
    out = {}
    for lv in levels:
        k = max(1, int(round(lv * len(c))))
        out[f"acc@cov{int(lv * 100)}"] = float(c[:k].mean())
    return out
