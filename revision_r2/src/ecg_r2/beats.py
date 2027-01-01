"""R2 beat extraction: one pipeline for annotated and detected R peaks, every database.

Differences from R1 (revision_r1/beats.py), all deliberate and documented:
  * Detector peaks are matched to annotations ONE-TO-ONE (matching.py), not nearest-only.
  * The TIMING STREAM is kept separately from the TARGET beats. With annotated peaks it is the
    annotated beats (as in R1). With detected peaks it is EVERY detection, matched or not, so
    RR features and neighbouring-beat context come from the detector alone; annotations give
    only the target's label and identity.
  * A frame is cut for every beat of the timing stream, and neighbouring-beat context is
    indexed along the timing stream. With annotated peaks and no unusable frames this equals
    R1 exactly (tests/test_r1_compat.py).
  * Every target carries a canonical beat identity: database | record | original annotation
    sample | annotation index (index in the record's full annotation file).
  * The per-record subsample (EXT_CAP) is drawn over annotation indices with R1's rule, for
    both peak sources, so annotated and detector arms subsample the same annotated beats.
  * A record can be cut to a time segment BEFORE filtering and resampling (R2-E4), so that no
    filtering, window rule, RR history or template crosses the segment boundary.
  * PTB-XL has no beat annotations: detected beats get label -1 and a detection-based identity
    (no record-level diagnosis is broadcast to beats).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .constants import PEAK_TOLERANCE_S, SUBSAMPLE_SEED
from .io import atomic_savez, fingerprint
from .matching import class_matching_rates, match_peaks
from .r1_resolver import ensure_snapshot_on_path

ensure_snapshot_on_path()
from revision_r1.beats import Pipeline, _norm, _resample  # noqa: E402
from src.data.beat_annotated import AAMI, LEAD, _pick_lead  # noqa: E402
from src.preprocessing.signal_ops import bandpass_filter, detect_r_peaks  # noqa: E402

EXTRACTION_VERSION = "r2-extract-1"


def pipeline(**overrides) -> Pipeline:
    return Pipeline(**overrides)


@dataclass
class RecordR2:
    db: str
    record: str
    mode: str                     # "annotation" | "detector" | "detector_unlabelled"
    fs: float                     # output sampling rate (125 Hz)
    timing: np.ndarray            # R positions of the timing stream (samples at fs)
    frames: np.ndarray            # [n_timing, L] frame of every timing beat (0 if unusable)
    frame_ok: np.ndarray          # [n_timing] bool
    tgt_t: np.ndarray             # [n_target] index of each target in the timing stream
    y: np.ndarray                 # [n_target] AAMI class (0..4), -1 if unlabelled
    ann_sample: np.ndarray        # [n_target] original-rate annotation sample (-1 if none)
    ann_index: np.ndarray         # [n_target] index in the full annotation file (-1 if none)
    a_idx: np.ndarray             # [n_target] index among the AAMI annotations (-1 if none)
    det_sample: np.ndarray        # [n_target] detection position at fs (-1 with annotations)
    sub: np.ndarray               # [n_target] bool, in the per-record subsample
    lead: str
    segment: Optional[Tuple[float, float]] = None
    matching: Dict = field(default_factory=dict)

    def beat_ids(self) -> np.ndarray:
        if self.mode == "detector_unlabelled":
            return np.array([f"{self.db}|{self.record}|det{int(s)}|{j}"
                             for j, s in enumerate(self.det_sample)])
        return np.array([f"{self.db}|{self.record}|{int(s)}|{int(i)}"
                         for s, i in zip(self.ann_sample, self.ann_index)])

    def n_targets(self) -> int:
        return int(len(self.tgt_t))


def _cut_frames(sig, timing, win, pre_n, L, norm):
    frames = np.zeros((len(timing), L), dtype=np.float32)
    ok = np.zeros(len(timing), bool)
    for i, p in enumerate(timing):
        a = int(p) - pre_n
        if a < 0:
            continue
        seg = sig[a:a + win]
        if seg.shape[0] < win // 2 or np.std(seg) < 1e-8:
            continue
        frames[i, :seg.shape[0]] = _norm(seg, norm)
        ok[i] = True
    return frames, ok


def _window(timing, rep, pipe: Pipeline, fs_out) -> Tuple[int, int]:
    rr = np.diff(timing)
    rr = rr[rr > 0]
    if pipe.winrule == "rr":
        med = np.median(rr) if rr.size else fs_out
        win = int(min(rep.input_length, max(8, round(rep.beat_window_rr_factor * med))))
    else:
        win = int(min(rep.input_length, round(rep.beat_window_rr_factor * fs_out)))
    pre_n = 0
    if pipe.window == "centered":
        pre_n, win = int(round(0.5 * fs_out)), int(rep.input_length)
    return win, pre_n


def _subsample_mask(n_ann: int, cap: Optional[int], seed: int) -> Optional[np.ndarray]:
    """R1's per-record subsample over AAMI annotation indices (None = keep all)."""
    if not cap or n_ann <= cap:
        return None
    rng = np.random.default_rng(seed)
    m = np.zeros(n_ann, bool)
    m[np.sort(rng.choice(np.arange(n_ann), cap, replace=False))] = True
    return m


def read_signal(db_dir: Path, rid: str, lead_db: str, sampfrom: int = 0,
                sampto: Optional[int] = None):
    import wfdb
    try:
        rec = wfdb.rdrecord(str(Path(db_dir) / rid), sampfrom=sampfrom, sampto=sampto)
        names, fs, P, n = rec.sig_name, float(rec.fs), rec.p_signal, int(rec.sig_len)
    except Exception:
        # CinC-2020 packaging of PTB-XL (.hea + MATLAB .mat): R1's reader
        if not (Path(db_dir) / f"{rid}.mat").exists():
            raise
        from src.data.wfdb_mat import parse_header, read_signal as read_mat
        hdr = parse_header(Path(db_dir) / f"{rid}.hea")
        P = read_mat(Path(db_dir) / f"{rid}.hea", hdr)[sampfrom:sampto]
        names, fs, n = hdr.sig_names, float(hdr.fs), int(hdr.n_samples)
    if lead_db == "ptbxl":
        from src.data.ptbxl import _lead_index
        li = _lead_index(list(names), "II")
    else:
        li = _pick_lead(names, LEAD.get(lead_db, ("II",)))
    sig = np.asarray(P[:, li], dtype=np.float64)
    if not np.isfinite(sig).all():
        sig = np.nan_to_num(sig)
    return sig, fs, names[li], n


def record_length_s(db_dir: Path, rid: str) -> float:
    import wfdb
    h = wfdb.rdheader(str(Path(db_dir) / rid))
    return float(h.sig_len) / float(h.fs)


def extract(db_dir, db: str, rid: str, cfg, pipe: Pipeline = Pipeline(), cap: Optional[int] = None,
            segment: Optional[Tuple[float, float]] = None, seed: int = SUBSAMPLE_SEED,
            labelled: bool = True) -> Optional[RecordR2]:
    """Extract one record (or one time segment of it). Returns None for unusable records."""
    import wfdb
    rep, pre = cfg.representation, cfg.preprocessing
    lead_db = {"incart": "incartdb"}.get(db, db)
    db_dir = Path(db_dir)
    try:
        if segment is not None:
            h = wfdb.rdheader(str(db_dir / rid))
            sampfrom = int(round(segment[0] * h.fs))
            sampto = min(int(round(segment[1] * h.fs)), int(h.sig_len))
        else:
            sampfrom, sampto = 0, None
        sig, fs, lead, _ = read_signal(db_dir, rid, lead_db, sampfrom, sampto)
    except Exception:  # noqa: BLE001
        return None
    if pipe.filt == "bp":
        sig = bandpass_filter(sig, fs, pre.bandpass_low, pre.bandpass_high, pre.filter_order)
    elif pipe.filt == "bp1-30":
        sig = bandpass_filter(sig, fs, 1.0, 30.0, pre.filter_order)
    fs_out = float(rep.sampling_rate)
    sig = _resample(sig, fs, fs_out, pipe.resample)
    scale = fs_out / fs
    L = int(rep.input_length)

    if not labelled:                                    # PTB-XL: detections only
        det = detect_r_peaks(sig, fs_out)
        if len(det) < pre.min_beats_per_record + 1:
            return None
        win, pre_n = _window(det, rep, pipe, fs_out)
        frames, ok = _cut_frames(sig, det, win, pre_n, L, pipe.norm)
        t = np.flatnonzero(ok)
        if not len(t):
            return None
        sub = np.ones(len(t), bool)
        if cap and len(t) > cap:
            rng = np.random.default_rng(seed)
            sub[:] = False
            sub[np.sort(rng.choice(len(t), cap, replace=False))] = True
        neg = np.full(len(t), -1, np.int64)
        return RecordR2(db, rid, "detector_unlabelled", fs_out, det.astype(np.int64), frames, ok,
                        t, neg.copy(), neg.copy(), neg.copy(), neg.copy(),
                        det[t].astype(np.int64), sub, lead, segment,
                        {"detected": int(len(det))})

    try:
        ann = wfdb.rdann(str(db_dir / rid), "atr")
    except Exception:  # noqa: BLE001
        return None
    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = np.asarray(ann.symbol)
    full_index = np.arange(len(samples))
    in_seg = np.ones(len(samples), bool)
    if segment is not None:
        in_seg = (samples >= sampfrom) & (samples < (sampto if sampto else samples.max() + 1))
    keep = in_seg & np.array([s in AAMI for s in symbols])
    a_samp, a_sym, a_full = samples[keep], symbols[keep], full_index[keep]
    a_pos = np.round((a_samp - sampfrom) * scale).astype(np.int64)
    if len(a_pos) < pre.min_beats_per_record + 1:
        return None
    labels = np.array([AAMI[s] for s in a_sym], dtype=np.int64)
    sub_mask = _subsample_mask(len(a_pos), cap, seed)

    if pipe.peaks == "annotation":
        timing = a_pos
        win, pre_n = _window(timing, rep, pipe, fs_out)
        frames, ok = _cut_frames(sig, timing, win, pre_n, L, pipe.norm)
        t = np.flatnonzero(ok)
        a_idx = t.copy()
        det_s = np.full(len(t), -1, np.int64)
        mode, matching = "annotation", {}
    else:
        det = detect_r_peaks(sig, fs_out).astype(np.int64)
        tol = int(PEAK_TOLERANCE_S * fs_out)               # 18 samples at 125 Hz, as R1
        res = match_peaks(a_pos, det, tol)
        matching = res.summary(fs_out)
        matching.update(class_matching_rates(labels, res))
        matching["tolerance_samples"] = tol
        timing = det
        if len(timing) < pre.min_beats_per_record + 1:
            return None
        win, pre_n = _window(timing, rep, pipe, fs_out)
        frames, ok = _cut_frames(sig, timing, win, pre_n, L, pipe.norm)
        good = ok[res.det_idx]
        t = res.det_idx[good]
        a_idx = res.ann_idx[good]
        det_s = det[t]
        matching["matched_with_usable_frame"] = int(good.sum())
        mode = "detector"
    if not len(t):
        return None
    sub = np.ones(len(t), bool) if sub_mask is None else sub_mask[a_idx]
    return RecordR2(db, rid, mode, fs_out, timing.astype(np.int64), frames, ok,
                    t.astype(np.int64), labels[a_idx], a_samp[a_idx], a_full[a_idx],
                    a_idx.astype(np.int64), det_s, sub, lead, segment, matching)


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #
def cache_key(db: str, pipe: Pipeline, cap, segment, seed, labelled, cfg) -> str:
    rep, pre = cfg.representation, cfg.preprocessing
    return fingerprint({"v": EXTRACTION_VERSION, "db": db, "pipe": asdict(pipe), "cap": cap,
                        "segment": segment, "seed": seed, "labelled": labelled,
                        "rep": {k: rep[k] for k in ("sampling_rate", "input_length",
                                                    "beat_window_rr_factor")},
                        "pre": {k: pre[k] for k in ("bandpass_low", "bandpass_high",
                                                    "filter_order", "min_beats_per_record")}})[:16]


def save_record(path: Path, r: RecordR2) -> None:
    import json
    atomic_savez(path, timing=r.timing, frames=r.frames, frame_ok=r.frame_ok, tgt_t=r.tgt_t,
                 y=r.y, ann_sample=r.ann_sample, ann_index=r.ann_index, a_idx=r.a_idx,
                 det_sample=r.det_sample, sub=r.sub,
                 meta=json.dumps({"db": r.db, "record": r.record, "mode": r.mode, "fs": r.fs,
                                  "lead": r.lead, "segment": r.segment,
                                  "matching": r.matching}, default=float))


def load_record(path: Path) -> RecordR2:
    import json
    z = np.load(path, allow_pickle=False)
    m = json.loads(str(z["meta"]))
    seg = tuple(m["segment"]) if m.get("segment") else None
    return RecordR2(m["db"], m["record"], m["mode"], float(m["fs"]), z["timing"], z["frames"],
                    z["frame_ok"], z["tgt_t"], z["y"], z["ann_sample"], z["ann_index"],
                    z["a_idx"], z["det_sample"], z["sub"], m["lead"], seg, m.get("matching", {}))


def extract_cached(cache_root: Path, db_dir, db: str, rid: str, cfg, pipe: Pipeline,
                   cap=None, segment=None, seed: int = SUBSAMPLE_SEED,
                   labelled: bool = True) -> Optional[RecordR2]:
    key = cache_key(db, pipe, cap, segment, seed, labelled, cfg)
    seg_tag = "" if segment is None else f"_{segment[0]:.1f}-{segment[1]:.1f}"
    f = Path(cache_root) / db / key / f"{rid}{seg_tag}.npz"
    miss = Path(str(f) + ".none")
    if f.exists():
        return load_record(f)
    if miss.exists():
        return None
    r = extract(db_dir, db, rid, cfg, pipe, cap, segment, seed, labelled)
    f.parent.mkdir(parents=True, exist_ok=True)
    if r is None:
        miss.write_text("unusable record\n")
        return None
    save_record(f, r)
    return r
