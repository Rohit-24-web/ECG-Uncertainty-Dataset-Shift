"""RR-interval features for each beat (inter-patient arrhythmia classification).

A supraventricular ectopic (S) beat often looks like a normal beat; what marks it is
that it arrives EARLY. A single 1.5 s beat window cannot show that, which is why the
waveform-only models reach almost no S sensitivity on DS2. The standard remedy
(de Chazal et al. 2004; Mondejar-Guerra et al. 2019) adds RR intervals, normalised by the
patient's own rhythm so that "early" is judged relative to each person's heart rate.

Eight features per beat, from the R-peak positions of the record:
    pre_rr, post_rr          seconds to the previous / next beat
    local_rr                 mean of the previous (up to) 10 RR intervals
    avg_rr                   median RR of the whole record (patient baseline)
    pre/avg, post/avg        prematurity and compensatory pause relative to the patient
    pre/local                prematurity relative to the recent rhythm
    post/pre                 compensatory-pause ratio
Edge beats with no neighbour fall back to the local / record value. Seconds are clipped
to [0, 3] and ratios to [0, 5] so a missed beat cannot produce extreme values.

The record median uses the whole record, as in the offline de Chazal protocol. A deployed
system would use a trailing average instead; the paper must say so.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

RR_FEATURE_NAMES = ("pre_rr", "post_rr", "local_rr", "avg_rr",
                    "pre_over_avg", "post_over_avg", "pre_over_local", "post_over_pre")
N_RR = len(RR_FEATURE_NAMES)


def rr_features(positions: Sequence[int], fs: float,
                idx: Optional[Sequence[int]] = None, local_n: int = 10) -> np.ndarray:
    """RR features for beats `idx` (default: all) of a record with R peaks `positions`
    (samples at `fs`). Returns float32 [len(idx), 8]."""
    p = np.asarray(positions, dtype=np.float64)
    n = len(p)
    idx = np.arange(n) if idx is None else np.asarray(idx, dtype=int)
    out = np.zeros((len(idx), N_RR), dtype=np.float32)
    if n < 2:
        return out
    rr = np.diff(p) / float(fs)                     # rr[k] = beat k -> beat k+1
    good = rr[rr > 0]
    avg = float(np.median(good)) if good.size else 1.0
    for j, i in enumerate(idx):
        pre = rr[i - 1] if i >= 1 else np.nan
        post = rr[i] if i < n - 1 else np.nan
        prev = rr[max(0, i - local_n):max(0, i)]
        prev = prev[prev > 0]
        local = float(prev.mean()) if prev.size else avg
        pre = local if not np.isfinite(pre) or pre <= 0 else pre
        post = local if not np.isfinite(post) or post <= 0 else post
        out[j] = (pre, post, local, avg, pre / avg, post / avg, pre / local, post / pre)
    out[:, :4] = np.clip(out[:, :4], 0.0, 3.0)
    out[:, 4:] = np.clip(out[:, 4:], 0.0, 5.0)
    return out


class RRScaler:
    """z-score fitted on the TRAINING beats only, then applied everywhere."""

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)

    def fit(self, rr: np.ndarray) -> "RRScaler":
        self.mean = rr.mean(0).astype(np.float32)
        self.std = np.maximum(rr.std(0), 1e-6).astype(np.float32)
        return self

    def transform(self, rr: np.ndarray) -> np.ndarray:
        return ((rr - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> Dict:
        return {"features": list(RR_FEATURE_NAMES), "mean": self.mean.tolist(),
                "std": self.std.tolist(), "fitted_on": "DS1 training records only"}

    @classmethod
    def from_dict(cls, d: Dict) -> "RRScaler":
        return cls(d["mean"], d["std"])


def append_rr(X: np.ndarray, rr: np.ndarray, scaler: RRScaler) -> np.ndarray:
    """[n, 187] waveform + [n, 8] scaled RR -> [n, 195]. Models named '...+RR' split it."""
    assert len(X) == len(rr), (X.shape, rr.shape)
    return np.concatenate([X.astype(np.float32), scaler.transform(rr)], axis=1)
