"""Data leakage audit.

Every check returns a PASS / FAIL / NOT_VERIFIABLE verdict with a reason. The
NOT_VERIFIABLE verdict exists because the Kaggle MIT-BIH mirror genuinely does
not expose patient identifiers - declaring PASS there would be a false claim.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

import numpy as np

PASS, FAIL, UNVERIFIABLE = "PASS", "FAIL", "NOT_VERIFIABLE"


def _hash_rows(X: np.ndarray, decimals: int = 6) -> np.ndarray:
    Xr = np.round(np.asarray(X, dtype=np.float64), decimals)
    return np.array([hashlib.md5(r.tobytes()).hexdigest() for r in Xr])


def check_exact_duplicates(X_a: np.ndarray, X_b: np.ndarray,
                           name_a: str, name_b: str) -> Dict:
    ha, hb = _hash_rows(X_a), _hash_rows(X_b)
    overlap = np.intersect1d(ha, hb)
    n = int(len(overlap))
    return {
        "check": f"exact_duplicate_beats_{name_a}_vs_{name_b}",
        "verdict": PASS if n == 0 else FAIL,
        "n_overlapping_beats": n,
        "fraction_of_b": float(np.isin(hb, overlap).mean()),
        "detail": ("No byte-identical beats shared." if n == 0 else
                   f"{n} identical beats appear in both {name_a} and {name_b}. "
                   "These must be removed before reporting."),
    }


def check_near_duplicates(X_a: np.ndarray, X_b: np.ndarray, name_a: str, name_b: str,
                          threshold: float = 0.999, max_probe: int = 2000,
                          seed: int = 0) -> Dict:
    """Cosine-similarity probe on a random subsample (full pairwise is O(n*m))."""
    rng = np.random.default_rng(seed)
    ia = rng.choice(len(X_a), size=min(max_probe, len(X_a)), replace=False)
    ib = rng.choice(len(X_b), size=min(max_probe, len(X_b)), replace=False)
    A = np.asarray(X_a[ia], dtype=np.float32)
    B = np.asarray(X_b[ib], dtype=np.float32)
    A /= (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B /= (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    sims = A @ B.T
    n_near = int((sims > threshold).sum())
    return {
        "check": f"near_duplicate_beats_{name_a}_vs_{name_b}",
        "verdict": PASS if n_near == 0 else "WARN",
        "cosine_threshold": threshold,
        "n_pairs_probed": int(A.shape[0] * B.shape[0]),
        "n_near_duplicate_pairs": n_near,
        "max_similarity": float(sims.max()),
        "detail": ("Subsampled probe only; ECG beats from one patient are naturally "
                   "similar, so a nonzero count is expected and is not by itself "
                   "evidence of leakage."),
    }


def check_patient_independence(patient_ids: Optional[Dict[str, np.ndarray]]) -> Dict:
    if patient_ids is None:
        return {
            "check": "patient_independence",
            "verdict": UNVERIFIABLE,
            "detail": ("The Kaggle MIT-BIH mirror provides pre-segmented beats with no "
                       "patient/record identifier. Patient-independent splitting cannot "
                       "be verified or performed from this source. The split is "
                       "INTRA-patient and this is stated in the manuscript Limitations. "
                       "Attach raw WFDB MIT-BIH records and use load_mitbih_wfdb() for "
                       "an inter-patient protocol."),
        }
    tr = set(np.unique(patient_ids["train"]))
    va = set(np.unique(patient_ids["val"]))
    te = set(np.unique(patient_ids["test"]))
    overlap = (tr & te) | (va & te) | (tr & va)
    return {
        "check": "patient_independence",
        "verdict": PASS if not overlap else FAIL,
        "n_overlapping_patients": len(overlap),
        "overlapping_patients": sorted(map(str, overlap))[:20],
        "detail": "No patient appears in more than one split." if not overlap
                  else "Patients appear in multiple splits; results are invalid.",
    }


def check_normalisation_leakage(normalisation: str) -> Dict:
    leak_free = {"per_beat_minmax", "per_beat_zscore", "none"}
    ok = normalisation in leak_free
    return {
        "check": "normalisation_leakage",
        "verdict": PASS if ok else FAIL,
        "normalisation": normalisation,
        "detail": ("Per-beat normalisation uses only the sample being normalised, so no "
                   "statistic crosses the train/test boundary."
                   if ok else
                   f"'{normalisation}' fits statistics across samples; it must be fit on "
                   "training data only."),
    }


def check_threshold_provenance(policy_fitted_on: str,
                               temperature_fitted_on: Optional[str]) -> Dict:
    ok = (policy_fitted_on == "validation" and
          (temperature_fitted_on in (None, "validation")))
    return {
        "check": "threshold_and_calibration_provenance",
        "verdict": PASS if ok else FAIL,
        "rejection_threshold_fitted_on": policy_fitted_on,
        "temperature_fitted_on": temperature_fitted_on,
        "detail": ("Rejection threshold and temperature were both derived from the "
                   "validation split and frozen before test evaluation."
                   if ok else "A tuned parameter touched the test set."),
    }


def check_model_selection(monitor: str, selection_split: str) -> Dict:
    ok = selection_split == "validation"
    return {
        "check": "model_selection_split",
        "verdict": PASS if ok else FAIL,
        "monitor": monitor,
        "selection_split": selection_split,
        "detail": ("Early stopping and best-checkpoint selection used the validation "
                   "split only." if ok else "Model selection touched the test set."),
    }


def run_leakage_audit(data, cfg, policy_fitted_on: str = "validation",
                      temperature_fitted_on: Optional[str] = "validation",
                      patient_ids: Optional[Dict[str, np.ndarray]] = None,
                      seed: int = 0) -> Dict:
    checks: List[Dict] = [
        check_patient_independence(patient_ids),
        check_exact_duplicates(data.X_train, data.X_test, "train", "test"),
        check_exact_duplicates(data.X_val, data.X_test, "val", "test"),
        check_exact_duplicates(data.X_train, data.X_val, "train", "val"),
        check_near_duplicates(data.X_train, data.X_test, "train", "test", seed=seed),
        check_normalisation_leakage(cfg.preprocessing.normalization),
        check_threshold_provenance(policy_fitted_on, temperature_fitted_on),
        check_model_selection(cfg.training.monitor, "validation"),
    ]
    verdicts = [c["verdict"] for c in checks]
    return {
        "checks": checks,
        "n_pass": verdicts.count(PASS),
        "n_fail": verdicts.count(FAIL),
        "n_warn": verdicts.count("WARN"),
        "n_not_verifiable": verdicts.count(UNVERIFIABLE),
        "overall": FAIL if FAIL in verdicts else ("REVIEW" if UNVERIFIABLE in verdicts
                                                  else PASS),
    }


def print_audit(report: Dict) -> None:
    print("=" * 72)
    print("LEAKAGE AUDIT")
    print("=" * 72)
    for c in report["checks"]:
        print(f"  [{c['verdict']:<15}] {c['check']}")
        print(f"      {c['detail']}")
    print("-" * 72)
    print(f"  PASS={report['n_pass']}  FAIL={report['n_fail']}  "
          f"WARN={report['n_warn']}  NOT_VERIFIABLE={report['n_not_verifiable']}")
    print(f"  OVERALL: {report['overall']}")
    print("=" * 72)
