"""Composition-aware AUROC (Reviewer 1 comment 2; Reviewer 3 comments 1 and 3; Reviewer 2 equations).

For a score s, the detection AUROC between a source mixture
    S ~ sum_c pi_c  P_c          (pi = source class proportions)
and an external mixture
    E ~ sum_k rho_k Q_k          (rho = external class proportions)
is, because AUROC = P(s_E > s_S) + 0.5 P(s_E = s_S) over independent pairs,

    AUROC = sum_c sum_k pi_c rho_k A_ck,    A_ck = AUROC(source class c, external class k).   (*)

(*) is exact, not an approximation, and is verified numerically by
`mixture_decomposition`. It makes the confound explicit: off-diagonal terms
A_ck (c != k) compare DIFFERENT classes and therefore mix class difficulty into
what is meant to be a domain comparison. Two corrected summaries follow:

    class-matched (one class)  A_cc
    class-stratified           AUROC_strat = sum_c w_c A_cc,   w_c >= 0, sum w_c = 1

Normal-only matching is the special case w = e_N. With beat-annotated external
data (INCART, SVDB) every class is available, so the abnormal classes the
clinical argument is about are no longer excluded.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def pairwise_auroc(source: np.ndarray, external: np.ndarray) -> float:
    """AUROC with external as positive class; nan if either side is empty."""
    if len(source) == 0 or len(external) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(source)), np.ones(len(external))]
    return float(roc_auc_score(y, np.r_[source, external]))


def mixture_decomposition(s_src: np.ndarray, y_src: np.ndarray,
                          s_ext: np.ndarray, y_ext: np.ndarray,
                          classes: Sequence[int], min_n: int = 20,
                          weights: Optional[Dict[int, float]] = None) -> Dict:
    """Decompose AUROC per equation (*) and report corrected summaries.

    y_ext must be REAL beat labels (INCART/SVDB) or, for PTB-XL, predicted labels
    clearly reported as a proxy. Classes with fewer than `min_n` beats on either
    side are excluded from the stratified average and listed.
    """
    classes = list(classes)
    pi = np.array([(y_src == c).mean() for c in classes])
    rho = np.array([(y_ext == c).mean() for c in classes])
    A = np.full((len(classes), len(classes)), np.nan)
    for i, c in enumerate(classes):
        for j, k in enumerate(classes):
            A[i, j] = pairwise_auroc(s_src[y_src == c], s_ext[y_ext == k])

    direct = pairwise_auroc(s_src, s_ext)
    reconstructed = float(np.nansum(np.outer(pi, rho) * A))

    n_src = np.array([(y_src == c).sum() for c in classes])
    n_ext = np.array([(y_ext == c).sum() for c in classes])
    usable = (n_src >= min_n) & (n_ext >= min_n)
    diag = np.diag(A)
    if weights is None:                       # default: external class proportions
        w = np.where(usable, rho, 0.0)
    else:
        w = np.array([weights.get(c, 0.0) if u else 0.0 for c, u in zip(classes, usable)])
    stratified = float((w * diag).sum() / w.sum()) if w.sum() > 0 else float("nan")

    return {
        "classes": classes, "pi_source": pi.tolist(), "rho_external": rho.tolist(),
        "A": A.tolist(), "auroc_direct": direct, "auroc_reconstructed": reconstructed,
        "identity_error": abs(direct - reconstructed),
        "class_matched": {int(c): float(d) for c, d, u in zip(classes, diag, usable) if u},
        "auroc_stratified": stratified, "stratified_weights": w.tolist(),
        "excluded_classes": [int(c) for c, u in zip(classes, usable) if not u],
        "composition_bias": direct - stratified,
    }


def _cluster_sampler(rec: np.ndarray, ids: np.ndarray):
    """Return f(chosen_ids) -> concatenated member indices, in chosen order."""
    pos = np.searchsorted(ids, rec)                  # cluster position of each element
    order = np.argsort(pos, kind="stable")           # members grouped, original order kept
    sizes = np.bincount(pos, minlength=len(ids))
    starts = np.r_[0, np.cumsum(sizes)[:-1]]

    def take(chosen: np.ndarray) -> np.ndarray:
        g = np.searchsorted(ids, chosen)
        n = sizes[g]
        total = int(n.sum())
        offs = np.repeat(starts[g] - np.r_[0, np.cumsum(n)[:-1]], n)
        return order[np.arange(total) + offs]
    return take


def _fast_auroc(source: np.ndarray, external: np.ndarray) -> float:
    """Mann-Whitney AUROC with tie correction; equals roc_auc_score, much faster."""
    from scipy.stats import rankdata
    n0, n1 = len(source), len(external)
    if n0 == 0 or n1 == 0:
        return float("nan")
    r = rankdata(np.r_[source, external])
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def cluster_bootstrap_auroc(s_src: np.ndarray, rec_src: np.ndarray,
                            s_ext: np.ndarray, rec_ext: np.ndarray,
                            n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> Dict:
    """Record-level (cluster) bootstrap CI for detection AUROC.

    Beats from one recording are correlated, so treating beats as independent
    (as a beat-level Mann-Whitney test does) understates uncertainty. Records are
    resampled with replacement on each side and all their beats follow.
    """
    rng = np.random.default_rng(seed)
    src_ids, ext_ids = np.unique(rec_src), np.unique(rec_ext)
    src_take, ext_take = _cluster_sampler(rec_src, src_ids), _cluster_sampler(rec_ext, ext_ids)
    stats = []
    for _ in range(n_boot):
        # Same rng.choice calls, in the same order, as the original loop-based version,
        # so the intervals are bit-for-bit reproducible; only the gather is vectorised.
        si = src_take(rng.choice(src_ids, len(src_ids)))
        ei = ext_take(rng.choice(ext_ids, len(ext_ids)))
        stats.append(_fast_auroc(s_src[si], s_ext[ei]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"auroc": pairwise_auroc(s_src, s_ext), "ci_low": float(lo), "ci_high": float(hi),
            "n_records_source": int(len(src_ids)), "n_records_external": int(len(ext_ids)),
            "n_boot": n_boot}
