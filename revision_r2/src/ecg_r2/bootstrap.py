"""Patient-cluster bootstrap for AUROC and classification metrics (R2-E5).

Unit of resampling: the patient (INCART patients; MIT-BIH records with 201 and 202 as one
patient; SVDB records and PTB-XL records where no patient identifier exists, disclosed).
Every replicate draws n_clusters clusters WITH replacement; a cluster drawn m times
contributes all its beats m times (multiplicities are kept as integer weights).

Exact, vectorised statistics
  AUROC: for clusters a (negative/reference side) and b (positive/shifted side) the
    Mann-Whitney count U[a, b] (ties 1/2) is computed once; for replicate weights w, v
        AUROC = (w^T U v) / ((w . n_neg) (v . n_pos)),
    which equals the AUROC of the concatenated resampled beats exactly.
  Confusion-matrix metrics: per-cluster confusion matrices C_k; a replicate's confusion is
    sum_k w_k C_k (exact).

Seeds. Several training seeds evaluated on the SAME beats share each replicate's clusters.
  Primary interval (seed-conditional): per replicate, the metric is computed for every seed
    and averaged; the 2.5/97.5 percentiles of these replicate means form the 95 % interval.
    It conditions on the observed training seeds. Interval endpoints are never averaged.
  Secondary (hierarchical): per replicate the seeds are also resampled with replacement,
    adding training-seed variability.

Designs.
  joint=False  reference and shifted sets come from different patients: their clusters are
               resampled independently.
  joint=True   both sets come from the same patients (e.g. two preprocessing pipelines of the
               same recordings, or two models / detectors on the same beats): one draw of
               clusters is applied to both sides.

Tests. Paired differences use the bootstrap null-shift test (Hall & Wilson 1991): under
  H0: delta = 0 the distribution of (delta_hat - delta) is approximated by
  (delta*_b - delta_hat), so the two-sided p-value is
      p = (1 + #{b : |delta*_b - delta_hat| >= |delta_hat|}) / (B + 1).
  Holm's step-down correction is applied within each pre-specified family.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import K, cluster_confusions, macro_f1, macro_f1_r1, per_class_from_confusion


# --------------------------------------------------------------------------- #
# clusters and replicate weights
# --------------------------------------------------------------------------- #
@dataclass
class ClusterIndex:
    labels: np.ndarray        # sorted unique cluster ids
    inv: np.ndarray           # cluster position of every row

    @classmethod
    def of(cls, ids) -> "ClusterIndex":
        labels, inv = np.unique(np.asarray(ids).astype(str), return_inverse=True)
        return cls(labels, inv.ravel())

    @property
    def k(self) -> int:
        return int(len(self.labels))

    def counts(self) -> np.ndarray:
        return np.bincount(self.inv, minlength=self.k)


def draw_indices(rng: np.random.Generator, k: int, n_boot: int) -> np.ndarray:
    """[n_boot, k] cluster indices drawn with replacement."""
    return rng.integers(0, k, size=(n_boot, k))


def weights_from_indices(idx: np.ndarray, k: int) -> np.ndarray:
    B = idx.shape[0]
    W = np.zeros((B, k), dtype=np.float64)
    np.add.at(W, (np.repeat(np.arange(B), idx.shape[1]), idx.ravel()), 1.0)
    return W


def replicate_weights(rng: np.random.Generator, k: int, n_boot: int) -> np.ndarray:
    return weights_from_indices(draw_indices(rng, k, n_boot), k)


def percentile_ci(x: np.ndarray, level: float = 0.95) -> Tuple[float, float, int]:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if not ok.any():
        return float("nan"), float("nan"), 0
    a = (1 - level) / 2
    lo, hi = np.percentile(x[ok], [100 * a, 100 * (1 - a)])
    return float(lo), float(hi), int(ok.sum())


def shifted_null_p(delta_hat: float, boot: np.ndarray) -> float:
    b = np.asarray(boot, dtype=np.float64)
    b = b[np.isfinite(b)]
    if not len(b) or not np.isfinite(delta_hat):
        return float("nan")
    exceed = np.sum(np.abs(b - delta_hat) >= abs(delta_hat))
    return float((1 + exceed) / (len(b) + 1))


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (NaN stays NaN and is not counted)."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if not m:
        return out.tolist()
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


# --------------------------------------------------------------------------- #
# AUROC
# --------------------------------------------------------------------------- #
def pair_counts(s_neg, inv_neg, k_neg, s_pos, inv_pos, k_pos) -> np.ndarray:
    """U[a, b] = sum over neg beats of cluster a and pos beats of cluster b of
    1[pos > neg] + 0.5 * 1[pos == neg]."""
    s_neg, s_pos = np.asarray(s_neg, np.float64), np.asarray(s_pos, np.float64)
    if not (np.isfinite(s_neg).all() and np.isfinite(s_pos).all()):
        raise ValueError("non-finite detector scores")
    U = np.zeros((k_neg, k_pos))
    if k_neg <= k_pos:
        for a in range(k_neg):
            na = np.sort(s_neg[inv_neg == a])
            if not len(na):
                continue
            lt = np.searchsorted(na, s_pos, side="left")
            le = np.searchsorted(na, s_pos, side="right")
            U[a] = np.bincount(inv_pos, weights=lt + 0.5 * (le - lt), minlength=k_pos)
    else:
        for b in range(k_pos):
            pb = np.sort(s_pos[inv_pos == b])
            if not len(pb):
                continue
            le = np.searchsorted(pb, s_neg, side="right")
            lt = np.searchsorted(pb, s_neg, side="left")
            val = (len(pb) - le) + 0.5 * (le - lt)
            U[:, b] = np.bincount(inv_neg, weights=val, minlength=k_neg)
    return U


def auroc_from_weights(U, n_neg, n_pos, Wn, Wp) -> np.ndarray:
    num = np.einsum("bi,ij,bj->b", Wn, U, Wp)
    den = (Wn @ n_neg) * (Wp @ n_pos)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


class AurocDesign:
    """Reference (negative) and shifted (positive) beats with their clusters, and the
    replicate weights shared by every seed and detector evaluated on these beats."""

    def __init__(self, neg_clusters, pos_clusters, joint: bool, n_boot: int, seed: int,
                 n_seeds: int = 1):
        self.cn, self.cp = ClusterIndex.of(neg_clusters), ClusterIndex.of(pos_clusters)
        self.joint, self.n_boot = joint, int(n_boot)
        rng = np.random.default_rng(seed)
        if joint:
            union = np.union1d(self.cn.labels, self.cp.labels)
            W = replicate_weights(rng, len(union), self.n_boot)
            self.Wn = W[:, np.searchsorted(union, self.cn.labels)]
            self.Wp = W[:, np.searchsorted(union, self.cp.labels)]
            self.n_units = int(len(union))
        else:
            self.Wn = replicate_weights(rng, self.cn.k, self.n_boot)
            self.Wp = replicate_weights(rng, self.cp.k, self.n_boot)
            self.n_units = self.cn.k + self.cp.k
        self.seed_draw = rng.integers(0, max(1, n_seeds), size=(self.n_boot, max(1, n_seeds)))
        self.n_seeds = max(1, n_seeds)

    def replicates(self, s_neg, s_pos) -> Tuple[float, np.ndarray]:
        U = pair_counts(s_neg, self.cn.inv, self.cn.k, s_pos, self.cp.inv, self.cp.k)
        nn, npos = self.cn.counts().astype(float), self.cp.counts().astype(float)
        point = float(U.sum() / (nn.sum() * npos.sum())) if nn.sum() and npos.sum() else float("nan")
        return point, auroc_from_weights(U, nn, npos, self.Wn, self.Wp)

    def mean_over_seeds(self, neg_by_seed: Sequence[np.ndarray], pos_by_seed: Sequence[np.ndarray],
                        level: float = 0.95) -> Dict:
        if len(neg_by_seed) != len(pos_by_seed) or not len(neg_by_seed):
            raise ValueError("need the same, non-zero number of seeds on both sides")
        S = len(neg_by_seed)
        pts, reps = zip(*(self.replicates(a, b) for a, b in zip(neg_by_seed, pos_by_seed)))
        R = np.vstack(reps)                              # [S, B]
        cond = np.nanmean(R, axis=0) if S > 1 else R[0]
        lo, hi, nv = percentile_ci(cond, level)
        sd = self.seed_draw[:, :S] % S
        hier = np.nanmean(R[sd.T, np.arange(self.n_boot)[None, :]], axis=0) if S > 1 else cond
        hlo, hhi, _ = percentile_ci(hier, level)
        return {"auroc": float(np.mean(pts)), "auroc_per_seed": [float(p) for p in pts],
                "auroc_seed_sd": float(np.std(pts, ddof=1)) if S > 1 else float("nan"),
                "ci_low": lo, "ci_high": hi, "ci_hier_low": hlo, "ci_hier_high": hhi,
                "n_seeds": S, "n_boot": self.n_boot, "n_boot_valid": nv,
                "n_clusters_ref": self.cn.k, "n_clusters_shift": self.cp.k,
                "n_beats_ref": int(len(self.cn.inv)), "n_beats_shift": int(len(self.cp.inv)),
                "resampling": "joint" if self.joint else "independent", "_reps": cond}

    def paired_difference(self, a_neg, a_pos, b_neg, b_pos, level: float = 0.95) -> Dict:
        """Mean-over-seeds AUROC of detector/model a minus b, both on THESE beats, with the
        same replicate clusters (pairing preserved)."""
        ra = self.mean_over_seeds(a_neg, a_pos, level)
        rb = self.mean_over_seeds(b_neg, b_pos, level)
        d = ra["_reps"] - rb["_reps"]
        dh = ra["auroc"] - rb["auroc"]
        lo, hi, nv = percentile_ci(d, level)
        return {"auroc_a": ra["auroc"], "auroc_b": rb["auroc"], "difference": dh,
                "ci_low": lo, "ci_high": hi, "p_value": shifted_null_p(dh, d),
                "n_boot_valid": nv, "n_clusters_ref": self.cn.k, "n_clusters_shift": self.cp.k}


# --------------------------------------------------------------------------- #
# classification metrics
# --------------------------------------------------------------------------- #
METRIC_NAMES = ("macro_f1", "macro_f1_pooled_seeds", "macro_f1_patient_mean",
                "balanced_accuracy", "accuracy",
                "Se_N", "Se_S", "PPV_S", "F1_S", "Se_V", "PPV_V", "F1_V", "Se_F", "PPV_F", "F1_F")
ESTIMANDS = {
    "macro_f1": "mean over training seeds of the macro-F1 of the confusion matrix pooled over "
                "all evaluation beats (primary)",
    "macro_f1_pooled_seeds": "macro-F1 of the confusion matrix pooled over beats AND seeds",
    "macro_f1_patient_mean": "mean over patients (clusters) of the per-patient macro-F1, "
                             "averaged over seeds",
}


def _metrics_from_C(C: np.ndarray) -> Dict[str, np.ndarray]:
    """C [..., k, k] -> metric arrays over the leading axes."""
    pc = per_class_from_confusion(C)
    tot = C.sum(axis=(-2, -1)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"macro_f1": np.nanmean(pc["f1"], axis=-1),
               "accuracy": np.where(tot > 0, np.trace(C, axis1=-2, axis2=-1) / np.where(tot > 0, tot, 1), np.nan),
               "balanced_accuracy": np.nanmean(pc["se"], axis=-1)}
    for i, c in enumerate("NSVF"):
        out[f"Se_{c}"], out[f"PPV_{c}"], out[f"F1_{c}"] = pc["se"][..., i], pc["ppv"][..., i], pc["f1"][..., i]
    return out


class ClassificationBootstrap:
    """Seeds x clusters confusion matrices on ONE set of evaluation beats."""

    def __init__(self, clusters, n_boot: int, seed: int):
        """clusters: the cluster id of every row, or the universe of cluster ids. Each run
        passed later carries its own 'cluster' array (one id per row); runs of different
        arms may then have different beats per cluster and are still paired at the cluster
        level. Where beat identities exist, callers first align runs by beat id."""
        self.ci = ClusterIndex.of(clusters)
        rng = np.random.default_rng(seed)
        self.idx = draw_indices(rng, self.ci.k, int(n_boot))
        self.W = weights_from_indices(self.idx, self.ci.k)
        self.n_boot = int(n_boot)
        self.seed_rng = np.random.default_rng(seed + 7919)

    def _inv(self, r: Dict) -> np.ndarray:
        if "cluster" not in r:
            if len(r["y"]) != len(self.ci.inv):
                raise ValueError("run without 'cluster' must be row-aligned with the clusters")
            return self.ci.inv
        c = np.asarray(r["cluster"]).astype(str)
        pos = np.searchsorted(self.ci.labels, c)
        pos = np.clip(pos, 0, self.ci.k - 1)
        if not np.array_equal(self.ci.labels[pos], c):
            raise ValueError("run contains clusters outside the bootstrap universe")
        return pos

    def confusions(self, runs: Sequence[Dict]) -> np.ndarray:
        """runs: [{'y','pred'[, 'cluster']}], one per seed."""
        return np.stack([cluster_confusions(r["y"], r["pred"], self._inv(r), self.ci.k) for r in runs])

    def evaluate(self, runs: Sequence[Dict], level: float = 0.95, keep_reps: bool = False) -> Dict:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)    # all-undefined per-class values
            return self._evaluate(runs, level, keep_reps)

    def _evaluate(self, runs: Sequence[Dict], level: float = 0.95, keep_reps: bool = False) -> Dict:
        C = self.confusions(runs).astype(np.float64)           # [S, k, 4, 4]
        S = C.shape[0]
        pooled = C.sum(1)                                       # [S, 4, 4]
        point = _metrics_from_C(pooled)
        pt = {m: float(np.nanmean(v)) if np.isfinite(v).any() else float("nan") for m, v in point.items()}
        pt["macro_f1_pooled_seeds"] = float(macro_f1(pooled.sum(0)))
        pt["macro_f1_r1conv"] = float(np.mean(macro_f1_r1(pooled)))
        per_pat = np.nanmean(per_class_from_confusion(C)["f1"], axis=-1)   # [S, k]
        pt["macro_f1_patient_mean"] = float(np.nanmean(per_pat))
        Cb = np.einsum("bk,skij->bsij", self.W, C)              # [B, S, 4, 4]
        mb = _metrics_from_C(Cb)
        reps = {m: np.nanmean(v, axis=1) for m, v in mb.items()}
        reps["macro_f1_pooled_seeds"] = macro_f1(Cb.sum(1))
        with np.errstate(invalid="ignore"):
            reps["macro_f1_patient_mean"] = np.nansum(self.W[:, None, :] * np.nan_to_num(per_pat, nan=0.0)[None], axis=2).sum(1) / \
                np.maximum((self.W[:, None, :] * np.isfinite(per_pat)[None]).sum(2).sum(1), 1)
        out = {"n_seeds": S, "n_clusters": self.ci.k, "n_beats": int(C[0].sum()), "n_clusters_with_beats": int((C[0].sum((1, 2)) > 0).sum()),
               "n_boot": self.n_boot}
        for m in METRIC_NAMES:
            lo, hi, nv = percentile_ci(reps[m], level)
            out[m], out[f"{m}_ci_low"], out[f"{m}_ci_high"] = pt.get(m, float("nan")), lo, hi
            out[f"{m}_n_valid"] = nv
        out["macro_f1_r1conv"] = pt["macro_f1_r1conv"]
        sup = np.einsum("bk,kc->bc", self.W, C[0].sum(-1))     # support per class per replicate
        for i, c in enumerate("NSVF"):
            out[f"reps_missing_{c}"] = int(np.sum(sup[:, i] == 0))
        out["macro_f1_seed_sd"] = float(np.std(point["macro_f1"], ddof=1)) if S > 1 else float("nan")
        # hierarchical: resample seeds too
        if S > 1:
            sd = self.seed_rng.integers(0, S, size=(self.n_boot, S))
            mf = mb["macro_f1"]                                  # [B, S]
            h = np.nanmean(np.take_along_axis(mf, sd, axis=1), axis=1)
            out["macro_f1_ci_hier_low"], out["macro_f1_ci_hier_high"], _ = percentile_ci(h, level)
        else:
            out["macro_f1_ci_hier_low"], out["macro_f1_ci_hier_high"] = out["macro_f1_ci_low"], out["macro_f1_ci_high"]
        if keep_reps:
            out["_reps"] = reps
        return out

    def paired(self, runs_a: Sequence[Dict], runs_b: Sequence[Dict], level: float = 0.95,
               metric: str = "macro_f1") -> Dict:
        """Difference a - b on the same beats and the same replicate clusters."""
        ra = self.evaluate(runs_a, level, keep_reps=True)
        rb = self.evaluate(runs_b, level, keep_reps=True)
        d = ra["_reps"][metric] - rb["_reps"][metric]
        dh = ra[metric] - rb[metric]
        lo, hi, nv = percentile_ci(d, level)
        return {f"{metric}_a": ra[metric], f"{metric}_b": rb[metric], "difference": dh,
                "ci_low": lo, "ci_high": hi, "p_value": shifted_null_p(dh, d),
                "n_boot_valid": nv, "n_clusters": self.ci.k, "n_beats": ra["n_beats"],
                "n_seeds_a": ra["n_seeds"], "n_seeds_b": rb["n_seeds"]}


def unpaired_difference(boot_a: ClassificationBootstrap, runs_a, boot_b: ClassificationBootstrap,
                        runs_b, level: float = 0.95, metric: str = "macro_f1") -> Dict:
    """Difference between results on DIFFERENT patient sets (independent resampling).
    Used only descriptively (e.g. R1 vs strict populations)."""
    ra = boot_a.evaluate(runs_a, level, keep_reps=True)
    rb = boot_b.evaluate(runs_b, level, keep_reps=True)
    n = min(boot_a.n_boot, boot_b.n_boot)
    d = ra["_reps"][metric][:n] - rb["_reps"][metric][:n]
    dh = ra[metric] - rb[metric]
    lo, hi, nv = percentile_ci(d, level)
    return {"difference": dh, "ci_low": lo, "ci_high": hi, "p_value": shifted_null_p(dh, d),
            "n_boot_valid": nv}


def align_runs(runs: Sequence[Dict], reference_ids: np.ndarray) -> List[Dict]:
    """Reorder each run's rows to `reference_ids` BY BEAT IDENTITY (never by row position)
    and verify the true labels agree. Raises if any beat is missing or labels differ."""
    ref = np.asarray(reference_ids).astype(str)
    out = []
    for r in runs:
        ids = np.asarray(r["beat_id"]).astype(str)
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("duplicate beat ids in a prediction file")
        pos = {b: i for i, b in enumerate(ids)}
        try:
            order = np.array([pos[b] for b in ref], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"beat {exc} missing from a run") from exc
        rr = {k: (np.asarray(v)[order] if isinstance(v, np.ndarray) and len(v) == len(ids) else v)
              for k, v in r.items()}
        out.append(rr)
    y0 = out[0]["y"]
    for rr in out[1:]:
        if not np.array_equal(rr["y"], y0):
            raise ValueError("true labels differ between runs for the same beat ids")
    return out


def common_ids(*id_arrays) -> np.ndarray:
    s = None
    for a in id_arrays:
        t = set(np.asarray(a).astype(str).tolist())
        s = t if s is None else s & t
    return np.array(sorted(s or []))
