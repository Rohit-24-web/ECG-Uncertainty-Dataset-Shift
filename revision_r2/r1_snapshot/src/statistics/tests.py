"""Statistical analysis for matched-seed model comparisons.

Deliberate design choices:
  * Both a paired t-test and a Wilcoxon signed-rank test are reported, together
    with a Shapiro-Wilk normality check on the paired differences, so the reader
    can see which test's assumptions hold rather than trusting one silently.
  * `min_achievable_p` warns when n is too small for the non-parametric test to
    ever reach alpha (with n=5, two-sided Wilcoxon bottoms out at p=0.0625).
  * Holm-Bonferroni correction is available for the multi-baseline comparison.
  * Effect size (Cohen's dz) and a bootstrap CI on the mean difference accompany
    every p-value.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats


def min_achievable_wilcoxon_p(n: int) -> float:
    """Smallest two-sided p the exact Wilcoxon signed-rank test can produce."""
    if n < 1:
        return 1.0
    return float(min(1.0, 2.0 / (2 ** n)))


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"boot_ci_low": float(lo), "boot_ci_high": float(hi), "n_boot": n_boot}


def paired_comparison(a: Sequence[float], b: Sequence[float],
                      name_a: str = "model_a", name_b: str = "model_b",
                      alpha: float = 0.05, seed: int = 0) -> Dict:
    """Compare two models across MATCHED seeds. `a` and `b` must be seed-aligned."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Seed-matched arrays required, got {a.shape} and {b.shape}")
    n = len(a)
    if n < 2:
        raise ValueError("Need at least 2 matched seeds for a paired comparison.")

    d = a - b
    sd = float(d.std(ddof=1))
    mean_d = float(d.mean())
    dz = mean_d / (sd + 1e-12)

    shapiro_p = float(stats.shapiro(d).pvalue) if 3 <= n <= 5000 else None
    t_stat, p_t = stats.ttest_rel(a, b)

    if np.allclose(d, 0):
        w_stat, p_w = float("nan"), 1.0
    else:
        w = stats.wilcoxon(a, b, zero_method="wilcox",
                           mode="exact" if n <= 25 else "approx")
        w_stat, p_w = float(w.statistic), float(w.pvalue)

    min_p = min_achievable_wilcoxon_p(n)
    half = float(stats.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n))

    normal_ok = (shapiro_p is None) or (shapiro_p > 0.05)
    preferred = "paired_t" if normal_ok else "wilcoxon"

    out = {
        "model_a": name_a, "model_b": name_b, "n_seeds": int(n),
        "mean_a": float(a.mean()), "std_a": float(a.std(ddof=1)),
        "mean_b": float(b.mean()), "std_b": float(b.std(ddof=1)),
        "mean_difference": mean_d, "std_difference": sd,
        "ci95_low": mean_d - half, "ci95_high": mean_d + half,
        "cohens_dz": float(dz),
        "effect_size_label": _effect_label(abs(dz)),
        "shapiro_p_on_differences": shapiro_p,
        "differences_plausibly_normal": bool(normal_ok),
        "paired_t_statistic": float(t_stat), "paired_t_p": float(p_t),
        "wilcoxon_statistic": w_stat, "wilcoxon_p": float(p_w),
        "min_achievable_wilcoxon_p": min_p,
        "wilcoxon_underpowered": bool(min_p > alpha),
        "preferred_test": preferred,
        "preferred_p": float(p_t) if preferred == "paired_t" else float(p_w),
        "alpha": alpha,
    }
    out["significant"] = bool(out["preferred_p"] < alpha)
    out.update(bootstrap_ci(d, seed=seed))
    if out["wilcoxon_underpowered"]:
        out["power_warning"] = (
            f"With n={n} matched seeds the exact two-sided Wilcoxon test cannot "
            f"produce p < {alpha} (minimum attainable p = {min_p:.4f}). "
            "Interpret the non-parametric result accordingly; use >= 6 seeds "
            "(this project's default is 10)."
        )
    return out


def _effect_label(dz: float) -> str:
    if dz < 0.2:
        return "negligible"
    if dz < 0.5:
        return "small"
    if dz < 0.8:
        return "medium"
    return "large"


def holm_bonferroni(pvalues: List[float], alpha: float = 0.05) -> Dict:
    """Step-down correction for comparing the proposed model against k baselines."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        running = max(running, val)
        adjusted[i] = min(1.0, running)
    return {"raw_p": p.tolist(), "adjusted_p": adjusted.tolist(),
            "reject": (adjusted < alpha).tolist(), "method": "holm-bonferroni",
            "alpha": alpha}


def compare_against_baselines(proposed: Sequence[float],
                              baselines: Dict[str, Sequence[float]],
                              proposed_name: str = "ECGNet",
                              alpha: float = 0.05, seed: int = 0) -> Dict:
    comps = {name: paired_comparison(proposed, vals, proposed_name, name,
                                     alpha=alpha, seed=seed)
             for name, vals in baselines.items()}
    names = list(comps)
    corr = holm_bonferroni([comps[n]["preferred_p"] for n in names], alpha)
    for i, n in enumerate(names):
        comps[n]["holm_adjusted_p"] = corr["adjusted_p"][i]
        comps[n]["significant_after_correction"] = corr["reject"][i]
    return {"comparisons": comps, "multiple_comparison_correction": corr}
