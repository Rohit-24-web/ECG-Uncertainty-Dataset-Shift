"""Model inputs from an R2 record, indexed along the timing stream.

Feature sets and their definitions are R1's (revision_r1/features.py): the same rr8 and
rr_causal functions are called, with the timing stream in place of R1's annotated positions,
and neighbouring-beat channels / templates are taken along the timing stream:

  xm2, xm1, xp1   frames of the timing beats two before, one before, one after the target
                  (zero channel where that beat does not exist or has no usable frame)
  tmpl            element-wise median of the usable frames of up to 50 PRECEDING timing beats

With annotated peaks and all frames usable this reproduces R1's inputs exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .r1_resolver import ensure_snapshot_on_path

ensure_snapshot_on_path()
from revision_r1.features import FEATURE_SETS, LATENCY, N_RR, Standardiser, rr_causal, shuffle_rr  # noqa: E402,F401
from src.data.rr_features import rr_features as rr8_features  # noqa: E402

TEMPLATE_N = 50


def _template(frames: np.ndarray, ok: np.ndarray, t: np.ndarray, n_prev: int = TEMPLATE_N) -> np.ndarray:
    out = np.zeros((len(t), frames.shape[1]), dtype=np.float32)
    okc = np.cumsum(np.r_[0, ok.astype(np.int64)])
    for k, ti in enumerate(t):
        lo = max(0, int(ti) - n_prev)
        if okc[ti] - okc[lo] == 0:
            continue
        sel = frames[lo:ti][ok[lo:ti]]
        out[k] = np.median(sel, axis=0)
    return out


def _neighbour(frames: np.ndarray, ok: np.ndarray, t: np.ndarray, k: int) -> np.ndarray:
    idx = t + k
    out = np.zeros((len(t), frames.shape[1]), dtype=np.float32)
    valid = (idx >= 0) & (idx < len(frames))
    v = np.flatnonzero(valid)
    good = ok[idx[v]]
    out[v[good]] = frames[idx[v[good]]]
    return out


def record_inputs(rec, feature_set: str) -> np.ndarray:
    """Inputs for every TARGET beat of an RecordR2 (one row each)."""
    chans, rr_kind, _ = FEATURE_SETS[feature_set]
    t = rec.tgt_t
    parts = []
    for c in chans:
        if c == "x0":
            parts.append(rec.frames[t])
        elif c == "tmpl":
            parts.append(_template(rec.frames, rec.frame_ok, t))
        else:
            parts.append(_neighbour(rec.frames, rec.frame_ok, t, {"xm2": -2, "xm1": -1, "xp1": 1}[c]))
    if rr_kind == "rr8":
        parts.append(rr8_features(rec.timing, rec.fs, t))
    elif rr_kind in ("rr_causal", "rr_causal_shuffled"):
        parts.append(rr_causal(rec.timing, rec.fs, t))
    return np.concatenate(parts, axis=1).astype(np.float32)


@dataclass
class Bundle:
    """Stacked inputs with full traceability of every row."""
    X: np.ndarray
    y: np.ndarray
    beat_id: np.ndarray
    record: np.ndarray
    patient: np.ndarray
    db: np.ndarray

    def __len__(self):
        return len(self.y)

    def subset(self, m: np.ndarray) -> "Bundle":
        return Bundle(self.X[m], self.y[m], self.beat_id[m], self.record[m], self.patient[m],
                      self.db[m])

    @staticmethod
    def empty(n_cols: int = 1) -> "Bundle":
        e = np.zeros(0, dtype="<U1")
        return Bundle(np.zeros((0, n_cols), np.float32), np.zeros(0, np.int64), e, e, e, e)

    @staticmethod
    def concat(parts: Sequence["Bundle"]) -> "Bundle":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Bundle.empty()
        return Bundle(*(np.concatenate([getattr(p, f) for p in parts])
                        for f in ("X", "y", "beat_id", "record", "patient", "db")))


def build_bundle(recs: Dict[str, object], records: Sequence[str], feature_set: str,
                 patient_of, use_subsample: bool = False, drop_q: bool = True) -> Bundle:
    parts = []
    for r in records:
        rec = recs.get(r)
        if rec is None:
            continue
        X = record_inputs(rec, feature_set)
        m = np.ones(rec.n_targets(), bool)
        if use_subsample:
            m &= rec.sub
        if drop_q:
            m &= (rec.y < 4)
        n = int(m.sum())
        parts.append(Bundle(X[m], rec.y[m], rec.beat_ids()[m], np.full(n, str(r)),
                            np.full(n, patient_of(rec.db, r)), np.full(n, rec.db)))
    return Bundle.concat(parts)


class TrainOnlyScaler:
    """R1's Standardiser (RR columns z-scored with TRAINING statistics), with a record of
    which rows and records it was fitted on (integrity check)."""

    def __init__(self, n_wave: int, n_rr: int):
        self.st = Standardiser(n_wave, n_rr)
        self.fit_records: List[str] = []
        self.n_fit_rows = 0

    def fit(self, b: Bundle) -> "TrainOnlyScaler":
        self.st.fit(b.X)
        self.fit_records = sorted(set(b.record.tolist()))
        self.n_fit_rows = len(b)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.st.transform(X)

    def to_dict(self) -> Dict:
        return {**self.st.to_dict(), "fit_records": self.fit_records, "n_fit_rows": self.n_fit_rows}
