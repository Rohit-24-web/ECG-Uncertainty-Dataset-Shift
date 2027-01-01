"""Model inputs built from whole records: RR features and neighbouring-beat context.

Every feature set is labelled by the information it needs at inference time
(Reviewer 1, comment 3):

  rr8         the submitted manuscript's eight RR features. NON-CAUSAL: RR_post needs the
              next beat, and RR_avg is the median over the WHOLE record (offline only).
  rr_causal   six features from past beats only: RR_pre, mean of the previous 10 RR,
              running median of the previous 300 RR (patient baseline so far), and the
              ratios RR_pre/run_med, RR_pre/local, local/run_med. Usable in real time
              with zero added delay.
  ctx_full    [x_{i-1}, x_i, x_{i+1}, template]   NON-CAUSAL (needs the next beat:
              one RR interval of latency, ~0.8 s at 75 bpm)
  ctx_causal  [x_{i-2}, x_{i-1}, x_i, template]   CAUSAL
  template    element-wise median of up to 50 PRECEDING beats of the record (causal)

A beat without a neighbour (start or end of a record) gets a zero channel. Inputs are
flattened to one row: n_channels x 187 waveform samples followed by the RR features.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from src.data.rr_features import rr_features as rr8_features

FEATURE_SETS = {
    #  name           channels                       rr          causal
    "wave":        (("x0",),                          None,       True),
    "rr8":         (("x0",),                          "rr8",      False),
    "rr_causal":   (("x0",),                          "rr_causal", True),
    "rr_causal_shuffled": (("x0",),                   "rr_causal_shuffled", True),
    "ctx_full":    (("xm1", "x0", "xp1", "tmpl"),     "rr8",      False),
    "ctx_causal":  (("xm2", "xm1", "x0", "tmpl"),     "rr_causal", True),
}
N_RR = {None: 0, "rr8": 8, "rr_causal": 6, "rr_causal_shuffled": 6}
LATENCY = {"wave": "none", "rr8": "next beat + whole record (offline)",
           "rr_causal": "none", "rr_causal_shuffled": "none",
           "ctx_full": "next beat + whole record (offline)", "ctx_causal": "none"}


def rr_causal(ann_pos: np.ndarray, fs: float, idx: Optional[Sequence[int]] = None,
              local_n: int = 10, base_n: int = 300) -> np.ndarray:
    """Six RR features that use only beats BEFORE beat i."""
    p = np.asarray(ann_pos, dtype=np.float64)
    n = len(p)
    idx = np.arange(n) if idx is None else np.asarray(idx, dtype=int)
    out = np.zeros((len(idx), 6), dtype=np.float32)
    rr = np.diff(p) / float(fs)                     # rr[k]: beat k -> k+1
    for j, i in enumerate(idx):
        past = rr[:max(0, i)]                        # intervals ending at or before beat i
        past = past[past > 0]
        pre = past[-1] if past.size else np.nan
        local = past[-local_n:].mean() if past.size else np.nan
        base = np.median(past[-base_n:]) if past.size else np.nan
        if not np.isfinite(pre):                     # first beat of a record: no history
            pre = local = base = 0.8
        out[j] = (pre, local, base, pre / base, pre / local, local / base)
    out[:, :3] = np.clip(out[:, :3], 0.0, 3.0)
    out[:, 3:] = np.clip(out[:, 3:], 0.0, 5.0)
    return out


def _template(X: np.ndarray, n_prev: int = 50) -> np.ndarray:
    T = np.zeros_like(X)
    for k in range(1, len(X)):
        T[k] = np.median(X[max(0, k - n_prev):k], axis=0)
    return T


def _shift(X: np.ndarray, k: int) -> np.ndarray:
    """Row i gets X[i+k] (zeros where that beat does not exist)."""
    S = np.zeros_like(X)
    if k > 0:
        S[:-k] = X[k:]
    elif k < 0:
        S[-k:] = X[:k]
    else:
        S[:] = X
    return S


def record_inputs(rb, fs: float, feature_set: str) -> np.ndarray:
    """Inputs for every beat of one record (rb: beats.RecordBeats)."""
    chans, rr_kind, _ = FEATURE_SETS[feature_set]
    parts = []
    cache = {}
    for c in chans:
        if c == "x0":
            parts.append(rb.X)
        elif c == "tmpl":
            cache.setdefault("tmpl", _template(rb.X))
            parts.append(cache["tmpl"])
        else:
            k = {"xm2": -2, "xm1": -1, "xp1": 1}[c]
            parts.append(_shift(rb.X, k))
    if rr_kind == "rr8":
        parts.append(rr8_features(rb.ann_pos, fs, rb.kept))
    elif rr_kind in ("rr_causal", "rr_causal_shuffled"):
        parts.append(rr_causal(rb.ann_pos, fs, rb.kept))
    return np.concatenate(parts, axis=1).astype(np.float32)


class Standardiser:
    """z-scores the RR columns with statistics of the TRAINING beats only."""

    def __init__(self, n_wave: int, n_rr: int):
        self.n_wave, self.n_rr = n_wave, n_rr
        self.mean = self.std = None

    def fit(self, X: np.ndarray) -> "Standardiser":
        if self.n_rr:
            r = X[:, self.n_wave:]
            self.mean, self.std = r.mean(0), np.maximum(r.std(0), 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.n_rr:
            return X
        X = X.copy()
        X[:, self.n_wave:] = (X[:, self.n_wave:] - self.mean) / self.std
        return X

    def to_dict(self) -> Dict:
        return {"mean": None if self.mean is None else self.mean.tolist(),
                "std": None if self.std is None else self.std.tolist()}


def build_split(recs: Dict, record_ids: List[str], fs: float, feature_set: str,
                use_subsample: bool = False, drop_q: bool = True):
    """Stack records -> (X, y, record_id). Q beats removed for the 4-class task."""
    Xs, ys, rs = [], [], []
    for r in record_ids:
        if r not in recs:
            continue
        rb = recs[r]
        X = record_inputs(rb, fs, feature_set)
        m = np.ones(len(rb.y), bool)
        if use_subsample:
            m &= rb.sub
        if drop_q:
            m &= rb.y < 4
        Xs.append(X[m]); ys.append(rb.y[m]); rs.append(np.full(int(m.sum()), str(r)))
    if not Xs:
        return np.zeros((0, 1), np.float32), np.zeros(0, np.int64), np.zeros(0, str)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(rs)


def shuffle_rr(X: np.ndarray, n_wave: int, seed: int) -> np.ndarray:
    """Control: permute the RR rows across beats, breaking their link to each beat."""
    X = X.copy()
    perm = np.random.default_rng(seed).permutation(len(X))
    X[:, n_wave:] = X[perm, n_wave:]
    return X
