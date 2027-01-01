"""Beat-annotated ECG sources through ONE preprocessing path.

Addresses:
  * Reviewer 3 comment 4 (familiarity claim untested): MIT-BIH from raw WFDB with
    patient identifiers, split by the de Chazal inter-patient protocol (DS1/DS2).
  * Reviewer 3 comment 3 (one external dataset) and Reviewer 1 comment 2
    (abnormal beats excluded): INCART and SVDB carry BEAT-LEVEL annotations in
    the MIT-BIH symbol set, so every AAMI class can be evaluated under shift
    without pseudo-labels.
  * A confound the reviewers did not raise but a later reviewer will: the
    submitted study compared Kaggle-mirror beats (Kachuee pipeline) with PTB-XL
    beats (our re-implementation). Here every source uses identical filtering,
    resampling, windowing and normalisation. `peaks="detector"` additionally
    replaces annotated R-peaks with the Pan-Tompkins detector used on PTB-XL, so
    R-peak placement cannot differ between source and external data either.

PhysioNet database slugs: mitdb, incartdb, svdb. Download once with
    wfdb.dl_database('<slug>', '<local dir>')
or attach the corresponding Kaggle mirrors.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..preprocessing.signal_ops import (bandpass_filter, detect_r_peaks, minmax_normalise,
                                        resample_to)

AAMI: Dict[str, int] = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
    "/": 4, "f": 4, "Q": 4,
}

# de Chazal et al. (2004) inter-patient division; paced records 102, 104, 107, 217 excluded.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
       "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]

# Preferred lead per database (closest available analogue of MLII / lead II).
LEAD = {"mitdb": ("MLII",), "incartdb": ("II",), "svdb": ("ECG1",)}


@dataclass
class BeatSet:
    X: np.ndarray            # [n, L]
    y: np.ndarray            # AAMI class index
    record: np.ndarray       # record id per beat (cluster unit for bootstrap)
    source: str
    lead_used: Dict[str, str]
    skipped: Dict[str, str]
    rr: Optional[np.ndarray] = None      # [n, 8] RR features when with_rr=True

    def class_counts(self) -> Dict[int, int]:
        u, c = np.unique(self.y, return_counts=True)
        return {int(k): int(v) for k, v in zip(u, c)}


def _pick_lead(sig_names: Sequence[str], prefs: Sequence[str]) -> int:
    names = [s.strip().upper() for s in sig_names]
    for p in prefs:
        if p.upper() in names:
            return names.index(p.upper())
    return 0


def load_annotated(db_dir: str | Path, db: str, cfg, records: Optional[Sequence[str]] = None,
                   peaks: str = "annotation", max_beats_per_record: Optional[int] = None,
                   seed: int = 0, with_rr: bool = False) -> BeatSet:
    """Extract AAMI-labelled beats in the shared 187-sample, 125 Hz format.

    peaks="annotation": R-peak positions from the reference annotations.
    peaks="detector":   Pan-Tompkins peaks, each matched to the nearest reference
                        annotation within 150 ms for its label (unmatched peaks dropped).
    """
    import wfdb

    db_dir = Path(db_dir)
    rep, pre = cfg.representation, cfg.preprocessing
    if records is None:
        records = sorted({p.stem for p in db_dir.glob("*.hea")})
    rng = np.random.default_rng(seed)

    Xs, ys, rs, rrs = [], [], [], []
    lead_used, skipped = {}, {}
    for rid in records:
        try:
            rec = wfdb.rdrecord(str(db_dir / rid))
            ann = wfdb.rdann(str(db_dir / rid), "atr")
        except Exception as exc:  # noqa: BLE001
            skipped[rid] = f"read error: {exc!r}"
            continue
        li = _pick_lead(rec.sig_name, LEAD.get(db, ("II",)))
        lead_used[rid] = rec.sig_name[li]
        fs = float(rec.fs)
        sig = np.asarray(rec.p_signal[:, li], dtype=np.float64)
        if not np.isfinite(sig).all():
            sig = np.nan_to_num(sig)
        sig = bandpass_filter(sig, fs, pre.bandpass_low, pre.bandpass_high, pre.filter_order)
        sig = resample_to(sig, fs, rep.sampling_rate)
        scale = rep.sampling_rate / fs

        a_pos = np.round(np.asarray(ann.sample) * scale).astype(int)
        a_sym = np.asarray(ann.symbol)
        keep = np.array([s in AAMI for s in a_sym])
        a_pos, a_sym = a_pos[keep], a_sym[keep]
        if len(a_pos) < pre.min_beats_per_record + 1:
            skipped[rid] = "too few labelled beats"
            continue

        if peaks == "detector":
            det = detect_r_peaks(sig, rep.sampling_rate)
            tol = int(0.15 * rep.sampling_rate)
            pos, sym = [], []
            for p in det:
                j = np.argmin(np.abs(a_pos - p))
                if abs(a_pos[j] - p) <= tol:
                    pos.append(p)
                    sym.append(a_sym[j])
            a_pos, a_sym = np.asarray(pos, dtype=int), np.asarray(sym)
            if len(a_pos) < pre.min_beats_per_record + 1:
                skipped[rid] = "too few detector-matched beats"
                continue

        rr = np.diff(a_pos)
        rr = rr[rr > 0]
        win = int(min(rep.input_length, max(8, round(rep.beat_window_rr_factor * np.median(rr)))))
        idx = np.arange(len(a_pos))
        if max_beats_per_record and len(idx) > max_beats_per_record:
            idx = np.sort(rng.choice(idx, max_beats_per_record, replace=False))
        if with_rr:
            # RR from EVERY labelled beat of the record (before any subsampling), so a
            # subsampled beat still sees its true neighbours.
            from .rr_features import rr_features
            feats = rr_features(a_pos, rep.sampling_rate)
        for i in idx:
            seg = sig[a_pos[i]:a_pos[i] + win]
            if seg.shape[0] < win // 2 or np.std(seg) < 1e-8:
                continue
            frame = np.zeros(rep.input_length, dtype=np.float32)
            frame[:seg.shape[0]] = minmax_normalise(seg)
            Xs.append(frame)
            ys.append(AAMI[a_sym[i]])
            rs.append(f"{db}:{rid}")
            if with_rr:
                rrs.append(feats[i])

    if not Xs:
        raise RuntimeError(f"No beats extracted from {db_dir} ({db}); skipped={skipped}")
    return BeatSet(np.stack(Xs), np.asarray(ys, dtype=np.int64), np.asarray(rs), db,
                   lead_used, skipped,
                   rr=np.stack(rrs).astype(np.float32) if with_rr else None)


def interpatient_split(db_dir: str | Path, cfg, val_fraction_records: float = 0.2,
                       seed: int = 0, peaks: str = "annotation") -> Dict[str, BeatSet]:
    """DS1 -> train/val by RECORD (no patient on both sides); DS2 -> test."""
    rng = np.random.default_rng(seed)
    ds1 = list(DS1)
    rng.shuffle(ds1)
    n_val = max(1, int(round(val_fraction_records * len(ds1))))
    val_recs, train_recs = sorted(ds1[:n_val]), sorted(ds1[n_val:])
    out = {
        "train": load_annotated(db_dir, "mitdb", cfg, train_recs, peaks=peaks),
        "val": load_annotated(db_dir, "mitdb", cfg, val_recs, peaks=peaks),
        "test": load_annotated(db_dir, "mitdb", cfg, DS2, peaks=peaks),
    }
    sets = {k: set(v.record) for k, v in out.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                or sets["val"] & sets["test"]), "record overlap between splits"
    return out


def record_label_broadcast_error(beats: BeatSet, target_class: int) -> Dict:
    """Quantify what broadcasting a record-level label to beats would do (Reviewer 1, comment 2).

    Simulates the PTB-XL situation on a beat-annotated corpus: every record that
    contains at least one beat of `target_class` is 'labelled' with that class,
    and the label is copied to all its beats. Returns the fraction of those beats
    whose true class differs -- the label noise pseudo-labelling would introduce.
    """
    recs = np.unique(beats.record[beats.y == target_class])
    mask = np.isin(beats.record, recs)
    n = int(mask.sum())
    wrong = int((beats.y[mask] != target_class).sum())
    return {"target_class": int(target_class), "records_flagged": int(len(recs)),
            "beats_in_flagged_records": n, "beats_mislabelled": wrong,
            "mislabel_rate": wrong / n if n else float("nan")}
