"""Cross-dataset / OOD detection evaluation.

The task: using an uncertainty score alone, separate in-distribution inputs
(MIT-BIH test beats) from external-domain inputs (PTB-XL beats). Positive class
= OOD, so a score that is HIGHER on PTB-XL yields AUROC > 0.5.

We do not assume the direction of the effect. `auroc` below is reported as-is; if
PTB-XL uncertainty is not higher, AUROC falls below 0.5 and that is the finding.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def fpr_at_tpr(id_scores: np.ndarray, ood_scores: np.ndarray,
               tpr_level: float = 0.95) -> Optional[float]:
    """FPR (fraction of ID flagged as OOD) at the threshold achieving `tpr_level`
    detection of OOD samples."""
    y = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    s = np.concatenate([id_scores, ood_scores])
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.searchsorted(tpr, tpr_level, side="left")
    if idx >= len(fpr):
        return None
    return float(fpr[idx])


def ood_detection_report(id_scores: np.ndarray, ood_scores: np.ndarray,
                         score_name: str = "predictive_entropy") -> Dict:
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
    s = np.concatenate([id_s, ood_s])

    auroc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    base_rate = float(len(ood_s) / len(y))

    # Effect size + non-parametric test on the two uncertainty distributions
    u_stat, p_mw = stats.mannwhitneyu(ood_s, id_s, alternative="two-sided")
    n1, n2 = len(ood_s), len(id_s)
    rank_biserial = float(1.0 - (2.0 * u_stat) / (n1 * n2))
    pooled_sd = np.sqrt(((n1 - 1) * ood_s.var(ddof=1) + (n2 - 1) * id_s.var(ddof=1))
                        / max(n1 + n2 - 2, 1))
    cohens_d = float((ood_s.mean() - id_s.mean()) / (pooled_sd + 1e-12))

    return {
        "score_name": score_name,
        "auroc": auroc,
        "auprc": auprc,
        "auprc_baseline_rate": base_rate,
        "fpr_at_95tpr": fpr_at_tpr(id_s, ood_s, 0.95),
        "n_id": int(n2), "n_ood": int(n1),
        "id_mean": float(id_s.mean()), "id_std": float(id_s.std(ddof=1)),
        "id_median": float(np.median(id_s)),
        "ood_mean": float(ood_s.mean()), "ood_std": float(ood_s.std(ddof=1)),
        "ood_median": float(np.median(ood_s)),
        "mean_difference": float(ood_s.mean() - id_s.mean()),
        "cohens_d": cohens_d,
        "rank_biserial": rank_biserial,
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(p_mw),
        "ood_uncertainty_higher": bool(ood_s.mean() > id_s.mean()),
        "interpretation_note": (
            "AUROC > 0.5 means the score is higher on PTB-XL. AUROC <= 0.5 is a valid "
            "negative result and must be reported as such. PTB-XL is ONE external "
            "domain (different hospital population, hardware, lead set and sampling "
            "rate); it does not represent all real-world distribution shift."
        ),
    }


def uncertainty_histograms(id_scores: np.ndarray, ood_scores: np.ndarray,
                           n_bins: int = 50) -> Dict:
    lo = float(min(id_scores.min(), ood_scores.min()))
    hi = float(max(id_scores.max(), ood_scores.max()))
    edges = np.linspace(lo, hi, n_bins + 1)
    return {
        "bin_edges": edges.tolist(),
        "id_density": np.histogram(id_scores, bins=edges, density=True)[0].tolist(),
        "ood_density": np.histogram(ood_scores, bins=edges, density=True)[0].tolist(),
    }
