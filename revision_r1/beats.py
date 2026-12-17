"""Beat extraction with every preprocessing choice exposed as a parameter.

The default `Pipeline()` reproduces src.data.beat_annotated.load_annotated exactly (the
format used in the submitted manuscript); tests/test_r1.py checks this beat for beat.
Each other field changes ONE processing step, which is what the harmonised
preprocessing ablation (Reviewer 1, comment 2) and the R-peak consistency analysis
(Reviewer 1, comment 4) need.

Unlike load_annotated, a record is returned whole and in temporal order, with the
position of every beat, so that causal and non-causal context can be built afterwards
and any subsampling is applied only at the very end.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.data.beat_annotated import AAMI, LEAD, _pick_lead
from src.preprocessing.signal_ops import (bandpass_filter, detect_r_peaks, minmax_normalise,
                                          resample_to)


@dataclass(frozen=True)
class Pipeline:
    peaks: str = "annotation"      # "annotation" | "detector" (Pan-Tompkins, as for PTB-XL)
    filt: str = "bp"               # "bp" (config band, 0.5-40 Hz) | "none" | "bp1-30"
    resample: str = "poly"         # "poly" (polyphase, default) | "linear"
    norm: str = "minmax"           # "minmax" (per beat, default) | "zscore"
    winrule: str = "rr"            # "rr" (1.2 x record median RR) | "fixed" (1.2 s)
    window: str = "rpeak"          # "rpeak" (starts at R, no P wave) | "centered" (R-0.5 s .. R+1.0 s)

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]

    def describe(self) -> str:
        d = asdict(self)
        base = asdict(Pipeline())
        diff = {k: v for k, v in d.items() if v != base[k]}
        return "default" if not diff else ", ".join(f"{k}={v}" for k, v in diff.items())


@dataclass
class RecordBeats:
    """All usable labelled beats of one record, in temporal order."""
    X: np.ndarray            # [n, 187]
    y: np.ndarray            # AAMI index (0..4)
    pos: np.ndarray          # R position of each beat (samples at 125 Hz)
    ann_pos: np.ndarray      # positions of ALL labelled beats (for RR), 125 Hz
    kept: np.ndarray         # index of each beat in ann_pos
    sub: np.ndarray          # bool: beat is in the per-record subsample used for externals
    lead: str
    peak_agreement: Optional[Dict] = None


def _resample(sig, fs_in, fs_out, how):
    if how == "poly":
        return resample_to(sig, fs_in, fs_out)
    n_out = int(round(len(sig) * fs_out / fs_in))
    t_in = np.arange(len(sig)) / fs_in
    return np.interp(np.arange(n_out) / fs_out, t_in, sig).astype(np.float32)


def _norm(seg, how):
    if how == "minmax":
        return minmax_normalise(seg)
    s = seg.std()
    return ((seg - seg.mean()) / (s if s > 1e-8 else 1.0)).astype(np.float32)


def extract_record(db_dir, db: str, rid: str, cfg, pipe: Pipeline = Pipeline(),
                   max_beats_per_record: Optional[int] = None, seed: int = 0) -> Optional[RecordBeats]:
    import wfdb
    rep, pre = cfg.representation, cfg.preprocessing
    db_dir = Path(db_dir)
    try:
        rec = wfdb.rdrecord(str(db_dir / rid))
        ann = wfdb.rdann(str(db_dir / rid), "atr")
    except Exception:  # noqa: BLE001
        return None
    lead_db = {"incart": "incartdb"}.get(db, db)
    li = _pick_lead(rec.sig_name, LEAD.get(lead_db, ("II",)))
    fs = float(rec.fs)
    sig = np.asarray(rec.p_signal[:, li], dtype=np.float64)
    if not np.isfinite(sig).all():
        sig = np.nan_to_num(sig)
    if pipe.filt == "bp":
        sig = bandpass_filter(sig, fs, pre.bandpass_low, pre.bandpass_high, pre.filter_order)
    elif pipe.filt == "bp1-30":
        sig = bandpass_filter(sig, fs, 1.0, 30.0, pre.filter_order)
    fs_out = rep.sampling_rate
    sig = _resample(sig, fs, fs_out, pipe.resample)
    scale = fs_out / fs

    a_pos = np.round(np.asarray(ann.sample) * scale).astype(int)
    a_sym = np.asarray(ann.symbol)
    keep = np.array([s in AAMI for s in a_sym])
    a_pos, a_sym = a_pos[keep], a_sym[keep]
    if len(a_pos) < pre.min_beats_per_record + 1:
        return None
    agreement = None
    if pipe.peaks == "detector":
        det = detect_r_peaks(sig, fs_out)
        tol = int(0.15 * fs_out)
        pos, sym, matched = [], [], set()
        for p in det:
            j = int(np.argmin(np.abs(a_pos - p)))
            if abs(a_pos[j] - p) <= tol:
                pos.append(p); sym.append(a_sym[j]); matched.add(j)
        agreement = {"annotated": int(len(a_pos)), "detected": int(len(det)),
                     "matched_annotations": len(matched), "matched_detections": len(pos),
                     "sensitivity": len(matched) / len(a_pos) if len(a_pos) else float("nan"),
                     "ppv": len(pos) / len(det) if len(det) else float("nan")}
        a_pos, a_sym = np.asarray(pos, dtype=int), np.asarray(sym)
        if len(a_pos) < pre.min_beats_per_record + 1:
            return None

    rr = np.diff(a_pos)
    rr = rr[rr > 0]
    if pipe.winrule == "rr":
        win = int(min(rep.input_length, max(8, round(rep.beat_window_rr_factor * np.median(rr)))))
    else:
        win = int(min(rep.input_length, round(rep.beat_window_rr_factor * fs_out)))
    pre_n = int(round(0.5 * fs_out)) if pipe.window == "centered" else 0
    if pipe.window == "centered":
        win = rep.input_length

    # the same per-record subsample load_annotated would draw (it re-seeds per call)
    sub_set = None
    if max_beats_per_record and len(a_pos) > max_beats_per_record:
        rng = np.random.default_rng(seed)
        sub_set = set(np.sort(rng.choice(np.arange(len(a_pos)), max_beats_per_record,
                                         replace=False)).tolist())
    Xs, ys, ps, kept, sub = [], [], [], [], []
    for i in range(len(a_pos)):
        a = a_pos[i] - pre_n
        if a < 0:
            continue
        seg = sig[a:a + win]
        if seg.shape[0] < win // 2 or np.std(seg) < 1e-8:
            continue
        frame = np.zeros(rep.input_length, dtype=np.float32)
        frame[:seg.shape[0]] = _norm(seg, pipe.norm)
        Xs.append(frame); ys.append(AAMI[a_sym[i]]); ps.append(a_pos[i]); kept.append(i)
        sub.append(sub_set is None or i in sub_set)
    if not Xs:
        return None
    return RecordBeats(np.stack(Xs), np.asarray(ys, np.int64), np.asarray(ps), a_pos,
                       np.asarray(kept), np.asarray(sub, bool), rec.sig_name[li], agreement)


def load_records(db_dir, db: str, records, cfg, cache: Path, pipe: Pipeline = Pipeline(),
                 max_beats_per_record: Optional[int] = None) -> Dict[str, RecordBeats]:
    """Extract (or read from cache) every record; returns {record_id: RecordBeats}."""
    cache = Path(cache) / db / pipe.key()
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "pipeline.json").write_text(json.dumps(asdict(pipe)))
    out = {}
    for rid in records:
        f = cache / f"{rid}_{max_beats_per_record or 0}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False)
            agr = json.loads(str(z["agreement"])) if "agreement" in z.files else None
            out[rid] = RecordBeats(z["X"], z["y"], z["pos"], z["ann_pos"], z["kept"], z["sub"],
                                   str(z["lead"]), agr)
            continue
        rb = extract_record(db_dir, db, rid, cfg, pipe, max_beats_per_record)
        if rb is None:
            continue
        np.savez_compressed(f, X=rb.X, y=rb.y, pos=rb.pos, ann_pos=rb.ann_pos, kept=rb.kept,
                            sub=rb.sub, lead=rb.lead,
                            agreement=json.dumps(rb.peak_agreement) if rb.peak_agreement else "null")
        out[rid] = rb
    return out
