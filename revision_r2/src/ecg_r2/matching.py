"""Deterministic one-to-one matching of detected R peaks to annotated beats (R2-E8).

R1 (revision_r1/beats.py) gave every detection the nearest annotation within 150 ms, so two
detections could share one annotation and that annotation's label was then used twice, and
unmatched detections were dropped from the RR stream.

Here each detection matches at most one annotation and each annotation at most one detection.
Among all such matchings within the tolerance, the one with the MOST matched pairs is chosen
and, among those, the one with the smallest total absolute timing error. Labels play no part.
The bipartite graph of feasible pairs splits into small connected components along the time
axis; each component is solved exactly with the Hungarian algorithm
(scipy.optimize.linear_sum_assignment). Remaining ties are broken by a fixed, documented rule
(earlier detection, then earlier annotation), so the result is deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class MatchResult:
    ann_idx: np.ndarray            # indices into the annotation array, matched pairs
    det_idx: np.ndarray            # indices into the detection array, same order
    delta: np.ndarray              # det - ann, samples
    n_ann: int
    n_det: int
    conflicts: Dict[str, int] = field(default_factory=dict)

    @property
    def n_matched(self) -> int:
        return int(len(self.ann_idx))

    def unmatched_ann(self) -> np.ndarray:
        m = np.ones(self.n_ann, bool)
        m[self.ann_idx] = False
        return np.flatnonzero(m)

    def unmatched_det(self) -> np.ndarray:
        m = np.ones(self.n_det, bool)
        m[self.det_idx] = False
        return np.flatnonzero(m)

    def summary(self, fs: float) -> Dict:
        d_ms = np.abs(self.delta) * 1000.0 / fs if len(self.delta) else np.zeros(0)
        return {"annotated": self.n_ann, "detected": self.n_det, "matched": self.n_matched,
                "unmatched_annotations": self.n_ann - self.n_matched,
                "unmatched_detections": self.n_det - self.n_matched,
                "sensitivity": self.n_matched / self.n_ann if self.n_ann else float("nan"),
                "ppv": self.n_matched / self.n_det if self.n_det else float("nan"),
                "abs_timing_error_ms_mean": float(d_ms.mean()) if d_ms.size else float("nan"),
                "abs_timing_error_ms_median": float(np.median(d_ms)) if d_ms.size else float("nan"),
                "abs_timing_error_ms_p95": float(np.percentile(d_ms, 95)) if d_ms.size else float("nan"),
                "abs_timing_error_ms_max": float(d_ms.max()) if d_ms.size else float("nan"),
                **self.conflicts}


def _components(pairs_a: np.ndarray, pairs_d: np.ndarray, n_a: int) -> List[np.ndarray]:
    """Connected components of the feasible-pair graph (union-find); returns pair indices."""
    parent = np.arange(n_a + int(pairs_d.max()) + 1 if len(pairs_d) else n_a)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, d in zip(pairs_a, pairs_d):
        ra, rd = find(a), find(n_a + d)
        if ra != rd:
            parent[max(ra, rd)] = min(ra, rd)
    roots = np.array([find(a) for a in pairs_a])
    comps = {}
    for k, r in enumerate(roots):
        comps.setdefault(int(r), []).append(k)
    return [np.asarray(v) for _, v in sorted(comps.items())]


def match_peaks(ann_pos, det_pos, tol: int) -> MatchResult:
    """One-to-one matching; `tol` in samples (inclusive)."""
    from scipy.optimize import linear_sum_assignment
    a = np.asarray(ann_pos, dtype=np.int64)
    d = np.asarray(det_pos, dtype=np.int64)
    if len(a) and np.any(np.diff(a) < 0):
        raise ValueError("annotation positions must be sorted")
    if len(d) and np.any(np.diff(d) < 0):
        raise ValueError("detection positions must be sorted")
    pa, pd_ = [], []
    lo = np.searchsorted(a, d - tol, side="left")
    hi = np.searchsorted(a, d + tol, side="right")
    for j in range(len(d)):
        for i in range(lo[j], hi[j]):
            pa.append(i)
            pd_.append(j)
    pa, pd_ = np.asarray(pa, dtype=np.int64), np.asarray(pd_, dtype=np.int64)
    conflicts = {
        "annotations_with_multiple_detections": int(np.sum(np.bincount(pa, minlength=len(a)) > 1))
        if len(pa) else 0,
        "detections_with_multiple_annotations": int(np.sum(np.bincount(pd_, minlength=len(d)) > 1))
        if len(pd_) else 0,
    }
    # what R1's nearest-annotation rule would have done
    r1 = r1_nearest_match(a, d, tol)
    conflicts["r1_rule_reused_annotations"] = int(len(r1["det_idx"]) - len(set(r1["ann_idx"])))
    if not len(pa):
        e = np.zeros(0, np.int64)
        return MatchResult(e, e, e, len(a), len(d), conflicts)
    out_a, out_d = [], []
    for comp in _components(pa, pd_, len(a)):
        ca, cd = pa[comp], pd_[comp]
        ua, ud = np.unique(ca), np.unique(cd)
        if len(ua) == 1 and len(ud) == 1:
            out_a.append(int(ua[0])); out_d.append(int(ud[0]))
            continue
        dist = np.abs(a[ca] - d[cd]).astype(np.float64)
        big = float(dist.sum() + 1.0) * 10.0
        M = np.zeros((len(ua), len(ud)))
        ia = np.searchsorted(ua, ca)
        idd = np.searchsorted(ud, cd)
        # feasible pairs: strongly negative (more matches first), then distance, then a tiny
        # deterministic preference for earlier detections and earlier annotations
        eps = 1e-6 / (len(ua) * len(ud) + 1)
        M[ia, idd] = dist - big + eps * (idd * len(ua) + ia)
        feasible = np.zeros_like(M, dtype=bool)
        feasible[ia, idd] = True
        r, c = linear_sum_assignment(M)
        for i, j in zip(r, c):
            if feasible[i, j]:
                out_a.append(int(ua[i])); out_d.append(int(ud[j]))
    order = np.argsort(out_a, kind="stable")
    ai = np.asarray(out_a, dtype=np.int64)[order]
    di = np.asarray(out_d, dtype=np.int64)[order]
    if len(ai) > 1 and (np.any(np.diff(ai) <= 0) or len(set(di.tolist())) != len(di)):
        raise AssertionError("matching is not one-to-one")
    return MatchResult(ai, di, d[di] - a[ai], len(a), len(d), conflicts)


def r1_nearest_match(ann_pos, det_pos, tol: int) -> Dict[str, np.ndarray]:
    """R1's rule, reproduced for the audit: each detection takes the nearest annotation
    within tol (np.argmin picks the first on ties); annotations may be reused."""
    a = np.asarray(ann_pos, dtype=np.int64)
    ai, di = [], []
    if len(a) == 0:
        return {"ann_idx": np.zeros(0, int), "det_idx": np.zeros(0, int)}
    for j, p in enumerate(np.asarray(det_pos, dtype=np.int64)):
        i = int(np.argmin(np.abs(a - p)))
        if abs(a[i] - p) <= tol:
            ai.append(i); di.append(j)
    return {"ann_idx": np.asarray(ai, int), "det_idx": np.asarray(di, int)}


def class_matching_rates(labels: np.ndarray, res: MatchResult, classes=(0, 1, 2, 3, 4)) -> Dict:
    lab = np.asarray(labels)
    matched = np.zeros(len(lab), bool)
    matched[res.ann_idx] = True
    out = {}
    for c in classes:
        m = lab == c
        out[f"n_annotated_c{c}"] = int(m.sum())
        out[f"n_matched_c{c}"] = int((matched & m).sum())
    return out
