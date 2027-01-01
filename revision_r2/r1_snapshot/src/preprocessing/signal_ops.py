"""ECG signal preprocessing.

Design constraint: PTB-XL beats must land in EXACTLY the representation the
MIT-BIH mirror uses, otherwise the cross-dataset comparison measures format
mismatch rather than domain shift.

The mirror (Kachuee et al., 2018) builds each beat as:
  1. band-limit + resample the record to 125 Hz
  2. detect R-peaks
  3. compute the median RR interval of the record
  4. take a window of length 1.2 * median_RR starting AT the R-peak
  5. zero-pad (right) to a fixed length of 187 samples
  6. min-max normalise each beat to [0, 1]

`extract_beats_kachuee` reproduces exactly that. All parameters come from config;
none are learned from data, so this pipeline cannot leak train->test information.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly, find_peaks


# --------------------------------------------------------------------------- #
# Filtering / resampling
# --------------------------------------------------------------------------- #
def bandpass_filter(sig: np.ndarray, fs: float, low: float = 0.5,
                    high: float = 40.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass. Removes baseline wander (low) and HF noise."""
    nyq = fs / 2.0
    high = min(high, nyq * 0.99)
    if low >= high:
        raise ValueError(f"Invalid band: low={low} high={high} for fs={fs}")
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    padlen = 3 * max(len(a), len(b))
    if sig.shape[-1] <= padlen:
        return sig.astype(np.float32)
    return filtfilt(b, a, sig, axis=-1).astype(np.float32)


def resample_to(sig: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling (anti-aliased). Exact for integer ratios like 500->125."""
    if int(fs_in) == int(fs_out):
        return sig.astype(np.float32)
    from math import gcd
    fi, fo = int(round(fs_in)), int(round(fs_out))
    g = gcd(fi, fo)
    return resample_poly(sig, fo // g, fi // g, axis=-1).astype(np.float32)


def minmax_normalise(beat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-beat min-max to [0,1] - matches the mirror. Leakage-free by construction."""
    lo = beat.min()
    rng = beat.max() - lo
    return ((beat - lo) / (rng + eps)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Signal quality
# --------------------------------------------------------------------------- #
def signal_quality_ok(sig: np.ndarray, max_flatline_fraction: float = 0.5) -> bool:
    """Reject non-finite, constant, or largely flat-lined signals."""
    if not np.isfinite(sig).all():
        return False
    if np.std(sig) < 1e-8:
        return False
    d = np.abs(np.diff(sig))
    flat = float((d < 1e-8).mean())
    return flat <= max_flatline_fraction


# --------------------------------------------------------------------------- #
# R-peak detection
# --------------------------------------------------------------------------- #
def detect_r_peaks(sig: np.ndarray, fs: float) -> np.ndarray:
    """Pan-Tompkins-style R-peak detection (derivative -> square -> integrate).

    Dependency-light and deterministic. Adequate for the clean, band-limited
    PTB-XL recordings used here; the resulting beat count per record is reported
    so degenerate records can be dropped rather than silently kept.
    """
    if sig.size < int(fs):
        return np.array([], dtype=int)
    x = sig - np.mean(sig)
    diff = np.diff(x, prepend=x[0])
    sq = diff ** 2
    win = max(1, int(0.150 * fs))
    integrated = np.convolve(sq, np.ones(win) / win, mode="same")

    thresh = np.mean(integrated) + 0.5 * np.std(integrated)
    min_dist = int(0.25 * fs)  # 240 bpm ceiling
    peaks, _ = find_peaks(integrated, height=thresh, distance=min_dist)
    if peaks.size == 0:
        return peaks

    # Refine each candidate to the local |signal| maximum (true R-peak location)
    search = max(1, int(0.05 * fs))
    refined = []
    for p in peaks:
        lo, hi = max(0, p - search), min(len(x), p + search + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.unique(np.asarray(refined, dtype=int))


# --------------------------------------------------------------------------- #
# Beat segmentation (mirror-compatible)
# --------------------------------------------------------------------------- #
def extract_beats_kachuee(sig: np.ndarray, fs: float, input_length: int = 187,
                          rr_factor: float = 1.2,
                          max_beats: Optional[int] = None,
                          min_beats: int = 5, return_rr: bool = False):
    """Segment a single-lead signal into fixed-length beats, mirror-compatible.

    Returns array [n_beats, input_length], each min-max normalised to [0,1] and
    right-zero-padded. Returns an empty (0, input_length) array if the record
    yields fewer than `min_beats` usable beats.
    """
    empty = np.zeros((0, input_length), dtype=np.float32)
    if return_rr:
        from ..data.rr_features import N_RR
        empty = (empty, np.zeros((0, N_RR), dtype=np.float32))
    if not signal_quality_ok(sig):
        return empty

    peaks = detect_r_peaks(sig, fs)
    if peaks.size < min_beats + 1:
        return empty

    rr = np.diff(peaks)
    rr = rr[rr > 0]
    if rr.size == 0:
        return empty
    kept: List[int] = []
    win = int(round(rr_factor * float(np.median(rr))))
    win = max(8, min(win, input_length))  # never longer than the fixed frame

    beats: List[np.ndarray] = []
    for k, p in enumerate(peaks):
        seg = sig[p:p + win]
        if seg.shape[0] < win // 2:      # truncated tail beat
            continue
        if not np.isfinite(seg).all() or np.std(seg) < 1e-8:
            continue
        frame = np.zeros(input_length, dtype=np.float32)
        frame[:seg.shape[0]] = minmax_normalise(seg)
        beats.append(frame)
        kept.append(k)
        if max_beats and len(beats) >= max_beats:
            break

    if len(beats) < min_beats:
        return empty
    if return_rr:
        from ..data.rr_features import rr_features
        return np.stack(beats).astype(np.float32), rr_features(peaks, fs, kept)
    return np.stack(beats).astype(np.float32)


def preprocess_record_to_beats(raw: np.ndarray, fs_in: float, cfg,
                               max_beats: Optional[int] = None, return_rr: bool = False):
    """Full record -> mirror-compatible beats: filter -> resample -> segment."""
    rep, pre = cfg.representation, cfg.preprocessing
    sig = np.asarray(raw, dtype=np.float64).ravel()
    if not signal_quality_ok(sig, pre.max_flatline_fraction):
        empty = np.zeros((0, rep.input_length), dtype=np.float32)
        if return_rr:
            from ..data.rr_features import N_RR
            return empty, np.zeros((0, N_RR), dtype=np.float32)
        return empty
    sig = bandpass_filter(sig, fs_in, pre.bandpass_low, pre.bandpass_high, pre.filter_order)
    sig = resample_to(sig, fs_in, rep.sampling_rate)
    return extract_beats_kachuee(
        sig, rep.sampling_rate,
        input_length=rep.input_length,
        rr_factor=rep.beat_window_rr_factor,
        max_beats=max_beats,
        min_beats=pre.min_beats_per_record,
        return_rr=return_rr,
    )


def validate_batch(X: np.ndarray, expected_length: int,
                   name: str = "X") -> Tuple[bool, List[str]]:
    """Pre-training validation: shapes, NaNs, infinities, ranges."""
    issues = []
    if X.ndim != 2:
        issues.append(f"{name}: expected 2-D [n, {expected_length}], got {X.shape}")
    elif X.shape[1] != expected_length:
        issues.append(f"{name}: expected length {expected_length}, got {X.shape[1]}")
    if not np.isfinite(X).all():
        issues.append(f"{name}: contains {int((~np.isfinite(X)).sum())} non-finite values")
    if X.size and (X.min() < -1e-3 or X.max() > 1.0 + 1e-3):
        issues.append(f"{name}: values outside [0,1] (min={X.min():.4f}, max={X.max():.4f})")
    return (len(issues) == 0), issues
