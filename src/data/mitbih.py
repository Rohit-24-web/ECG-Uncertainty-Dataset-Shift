"""MIT-BIH (Kaggle 'heartbeat' mirror) loading and splitting.

IMPORTANT SCIENTIFIC LIMITATION - read before interpreting any result:

The Kaggle mirror ships pre-segmented beats with NO patient/record identifier
column. Patient-independent (inter-patient) splitting is therefore IMPOSSIBLE
from this source. We do not claim it.

What we do instead, and why:
  * The mirror's own train/test files are used as-is for the final test set, so
    our numbers are comparable with the large body of published work that uses
    the same split.
  * The validation set is carved out of the TRAIN file only, stratified by class.
  * We state explicitly in the manuscript that this is an INTRA-PATIENT split and
    that absolute performance is therefore optimistic relative to an
    inter-patient (AAMI-recommended DS1/DS2) protocol.

If you later attach the raw WFDB MIT-BIH records, `load_mitbih_wfdb` gives a
patient-independent alternative and `SplitInfo.patient_independent` becomes True.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class SplitInfo:
    strategy: str
    patient_independent: bool
    n_train: int
    n_val: int
    n_test: int
    val_fraction: float
    seed: int
    source: str
    caveat: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ECGData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    split_info: SplitInfo

    def summary(self) -> Dict:
        def dist(y):
            u, c = np.unique(y, return_counts=True)
            return {int(k): int(v) for k, v in zip(u, c)}
        return {
            "shapes": {"train": list(self.X_train.shape),
                       "val": list(self.X_val.shape),
                       "test": list(self.X_test.shape)},
            "class_distribution": {"train": dist(self.y_train),
                                   "val": dist(self.y_val),
                                   "test": dist(self.y_test)},
            "split_info": self.split_info.to_dict(),
        }


def load_mitbih(train_csv: str | Path, test_csv: str | Path,
                val_fraction: float = 0.15, seed: int = 0,
                expected_length: Optional[int] = None) -> ECGData:
    tr = pd.read_csv(train_csv, header=None).values.astype(np.float32)
    te = pd.read_csv(test_csv, header=None).values.astype(np.float32)

    X_full, y_full = tr[:, :-1], tr[:, -1].astype(np.int64)
    X_test, y_test = te[:, :-1], te[:, -1].astype(np.int64)

    if expected_length is not None and X_full.shape[1] != expected_length:
        raise ValueError(
            f"MIT-BIH signal length is {X_full.shape[1]} but config.representation."
            f"input_length is {expected_length}. Update the config rather than "
            "silently resizing - the input representation must be consistent."
        )

    # Stratified validation carve-out from TRAIN ONLY. Test file never touched.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full, y_full, test_size=val_fraction, random_state=seed, stratify=y_full
    )

    info = SplitInfo(
        strategy="stratified_random_intra_patient",
        patient_independent=False,
        n_train=len(y_tr), n_val=len(y_val), n_test=len(y_test),
        val_fraction=val_fraction, seed=seed,
        source=str(Path(train_csv).parent),
        caveat=("Kaggle mirror exposes no patient identifier; split is INTRA-patient. "
                "Absolute scores are optimistic vs. an inter-patient AAMI DS1/DS2 "
                "protocol. Reported in Limitations."),
    )
    return ECGData(X_tr, y_tr, X_val, y_val, X_test, y_test, info)


def class_weights(y: np.ndarray, num_classes: int, power: float = 1.0) -> np.ndarray:
    """Inverse-frequency class weights, normalised to mean 1.

    `power` softens the weighting: 1.0 is full inverse frequency, 0.5 is
    square-root weighting. On MIT-BIH the N:F ratio exceeds 100:1, and full
    inverse-frequency weighting makes early training collapse onto the rarest
    class. The exponent is a hyperparameter selected on VALIDATION macro-F1,
    never on test.
    """
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = (counts.sum() / (num_classes * counts)) ** float(power)
    return (w / w.mean()).astype(np.float32)


def load_mitbih_wfdb(records_dir: str | Path, cfg, aami_map: Optional[Dict] = None):
    """Patient-independent alternative if raw WFDB MIT-BIH records are attached.

    Not used by default (the Kaggle mirror is the primary source), but present so
    the inter-patient protocol can be run without rewriting the pipeline.
    Returns (X, y, patient_ids).
    """
    import wfdb
    from ..preprocessing.signal_ops import (bandpass_filter, resample_to,
                                            minmax_normalise)

    AAMI = aami_map or {
        "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
        "A": 1, "a": 1, "J": 1, "S": 1,
        "V": 2, "E": 2,
        "F": 3,
        "/": 4, "f": 4, "Q": 4,
    }
    records_dir = Path(records_dir)
    rec_ids = sorted({p.stem for p in records_dir.glob("*.hea")})
    if not rec_ids:
        raise FileNotFoundError(f"No .hea records under {records_dir}")

    rep = cfg.representation
    Xs, ys, pids = [], [], []
    for rid in rec_ids:
        rec = wfdb.rdrecord(str(records_dir / rid))
        ann = wfdb.rdann(str(records_dir / rid), "atr")
        sig = np.asarray(rec.p_signal)[:, 0]
        fs = float(rec.fs)
        sig = bandpass_filter(sig, fs, cfg.preprocessing.bandpass_low,
                              cfg.preprocessing.bandpass_high,
                              cfg.preprocessing.filter_order)
        scale = rep.sampling_rate / fs
        sig = resample_to(sig, fs, rep.sampling_rate)
        peaks = (np.asarray(ann.sample) * scale).astype(int)
        syms = list(ann.symbol)

        valid = [(p, s) for p, s in zip(peaks, syms) if s in AAMI]
        if len(valid) < cfg.preprocessing.min_beats_per_record + 1:
            continue
        vp = np.array([p for p, _ in valid])
        rr = np.diff(vp)
        rr = rr[rr > 0]
        if rr.size == 0:
            continue
        win = int(min(rep.input_length,
                      max(8, round(rep.beat_window_rr_factor * np.median(rr)))))
        for p, s in valid:
            seg = sig[p:p + win]
            if seg.shape[0] < win // 2 or np.std(seg) < 1e-8:
                continue
            frame = np.zeros(rep.input_length, dtype=np.float32)
            frame[:seg.shape[0]] = minmax_normalise(seg)
            Xs.append(frame)
            ys.append(AAMI[s])
            pids.append(rid)
    return np.stack(Xs), np.asarray(ys, dtype=np.int64), np.asarray(pids)
