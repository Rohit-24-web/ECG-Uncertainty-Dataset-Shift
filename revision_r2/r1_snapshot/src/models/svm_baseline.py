"""Classical (non-deep) baseline: handcrafted morphological features + linear SVM.

Feature set (all computed on the same 187-sample, 125 Hz, [0,1]-scaled beat that
the neural models receive - identical inputs, fair comparison):

  Morphology (8)  : R-amplitude, beat mean/std/skew/kurtosis, min, ptp, energy
  Duration (3)    : effective beat length (non-padded), QRS width proxy at 50%
                    and 25% of peak prominence
  Shape (6)       : area under curve, area before/after R-peak, ratio of the two,
                    number of zero-crossings of the first derivative, max |slope|
  Wavelet (12)    : energy of 4 Daubechies-4 DWT detail levels + 2 approximation
                    levels, log-scaled  (falls back to band energies if PyWavelets
                    is unavailable)
  Spectral (4)    : spectral centroid, spectral entropy, low/high band power ratio

Standardisation is fit on TRAINING DATA ONLY (sklearn Pipeline), so there is no
normalisation leakage. LinearSVC is used for tractability on ~90k beats; it is
given class_weight='balanced' to match the imbalance handling of the neural models.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

FEATURE_NAMES: List[str] = []


def _dwt_energies(beat: np.ndarray) -> np.ndarray:
    try:
        import pywt
        # db4 at level 4 exceeds the safe depth for a 187-sample beat: every
        # coefficient would be a boundary artifact. Cap at the level pywt itself
        # considers valid for this signal length.
        max_level = pywt.dwt_max_level(len(beat), pywt.Wavelet("db4").dec_len)
        if max_level < 1:
            # Beat is shorter than one db4 filter span (very short effective
            # length after padding removal). No valid decomposition exists, so
            # forcing level=1 would produce pure boundary artifacts. Use the
            # spectral fallback instead.
            raise ValueError("beat too short for db4 decomposition")
        level = min(4, max_level)
        coeffs = pywt.wavedec(beat, "db4", level=level)
        e = [float(np.sum(c ** 2)) for c in coeffs]
        while len(e) < 6:
            e.append(0.0)
        return np.log1p(np.asarray(e[:6], dtype=np.float64))
    except Exception:  # noqa: BLE001 - deterministic fallback, no silent NaNs
        spec = np.abs(np.fft.rfft(beat)) ** 2
        bands = np.array_split(spec, 6)
        return np.log1p(np.asarray([b.sum() for b in bands], dtype=np.float64))


def extract_features(X: np.ndarray, fs: float = 125.0) -> np.ndarray:
    """X: [n, L] -> features [n, D]. Deterministic, stateless, no fitting."""
    global FEATURE_NAMES
    feats = []
    eps = 1e-8
    for beat in np.asarray(X, dtype=np.float64):
        nz = np.nonzero(beat > 1e-6)[0]
        eff_len = int(nz[-1] + 1) if nz.size else len(beat)
        b = beat[:eff_len] if eff_len > 8 else beat
        r_idx = int(np.argmax(b))
        r_amp = float(b[r_idx])

        d = np.diff(b, prepend=b[0])
        # QRS width proxies: contiguous run around R above fraction of peak
        widths = []
        for frac in (0.5, 0.25):
            thr = r_amp * frac
            lo = r_idx
            while lo > 0 and b[lo] > thr:
                lo -= 1
            hi = r_idx
            while hi < len(b) - 1 and b[hi] > thr:
                hi += 1
            widths.append((hi - lo) / fs)

        area = float(np.trapezoid(b)) if hasattr(np, "trapezoid") else float(np.trapz(b))
        area_pre = float(np.sum(b[:r_idx + 1]))
        area_post = float(np.sum(b[r_idx:]))

        spec = np.abs(np.fft.rfft(b)) ** 2
        freqs = np.fft.rfftfreq(len(b), d=1.0 / fs)
        p = spec / (spec.sum() + eps)
        centroid = float((freqs * p).sum())
        spec_entropy = float(-(p * np.log(p + eps)).sum())
        low = float(spec[freqs <= 10].sum())
        high = float(spec[freqs > 10].sum())

        row = np.array([
            r_amp, float(b.mean()), float(b.std()), float(skew(b)), float(kurtosis(b)),
            float(b.min()), float(np.ptp(b)), float((b ** 2).sum()),
            eff_len / fs, widths[0], widths[1],
            area, area_pre, area_post, area_pre / (area_post + eps),
            float(np.sum(np.diff(np.sign(d)) != 0)), float(np.abs(d).max()),
            centroid, spec_entropy, low / (high + eps), float(np.median(b)),
        ], dtype=np.float64)
        row = np.concatenate([row, _dwt_energies(b)])
        feats.append(row)

    if not FEATURE_NAMES:
        FEATURE_NAMES = ([
            "r_amplitude", "mean", "std", "skew", "kurtosis", "min", "peak_to_peak",
            "energy", "effective_duration_s", "qrs_width_50_s", "qrs_width_25_s",
            "auc", "auc_pre_r", "auc_post_r", "auc_ratio", "n_slope_sign_changes",
            "max_abs_slope", "spectral_centroid_hz", "spectral_entropy",
            "low_high_power_ratio", "median",
        ] + [f"dwt_log_energy_{i}" for i in range(6)])

    F = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def build_svm(seed: int = 0, calibrated: bool = True):
    """Pipeline: StandardScaler (fit on train only) -> LinearSVC.

    `calibrated=True` wraps in CalibratedClassifierCV so the SVM emits
    probabilities and can be included in the calibration/uncertainty tables on
    equal footing. Calibration is fit by internal CV on the TRAINING split only.
    """
    svc = LinearSVC(C=1.0, class_weight="balanced", random_state=seed,
                    max_iter=5000, dual="auto")
    if calibrated:
        svc = CalibratedClassifierCV(svc, method="sigmoid", cv=3)
    return Pipeline([("scaler", StandardScaler()), ("clf", svc)])


def fit_predict_svm(X_train: np.ndarray, y_train: np.ndarray,
                    X_eval_list: List[np.ndarray], seed: int = 0,
                    max_train: int = 60000) -> Tuple[List[np.ndarray], List[np.ndarray], dict]:
    """Returns (per-eval-set predictions, per-eval-set probabilities, metadata)."""
    rng = np.random.default_rng(seed)
    if len(y_train) > max_train:
        idx = rng.choice(len(y_train), size=max_train, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]

    F_tr = extract_features(X_train)
    model = build_svm(seed=seed)
    model.fit(F_tr, y_train)

    preds, probs = [], []
    for Xe in X_eval_list:
        Fe = extract_features(Xe)
        probs.append(model.predict_proba(Fe).astype(np.float32))
        preds.append(model.predict(Fe).astype(np.int64))
    meta = {"n_features": int(F_tr.shape[1]), "feature_names": FEATURE_NAMES,
            "n_train_used": int(len(y_train)), "subsampled": bool(len(y_train) == max_train)}
    return preds, probs, meta
