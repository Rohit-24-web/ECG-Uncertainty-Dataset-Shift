"""PTB-XL as an EXTERNAL DOMAIN for distribution-shift analysis.

THE LABEL PROBLEM (this is the crux of the whole study, so it is enforced in code):

MIT-BIH gives beat-level annotations. PTB-XL gives RECORD-level diagnostic
statements over a 10-second 12-lead strip. A record carrying the statement 'PVC'
contains a handful of ventricular beats among mostly normal ones. Propagating the
record label to every extracted beat manufactures false ground truth and would
make any reported "cross-dataset accuracy" meaningless.

Therefore this module returns beats with NO beat-level class labels. PTB-XL is used
for:
  (a) distribution-shift / OOD detection - can the model's uncertainty separate
      ID (MIT-BIH test) from external-domain (PTB-XL) inputs?
  (b) uncertainty-distribution comparison and risk-coverage behaviour under shift.

One restricted supervised probe IS defensible and is provided separately:
`load_ptbxl_norm_probe` selects records whose ONLY diagnostic statement is NORM
(sinus rhythm, no ectopy reported). For those records the assumption "every beat
is class N" is clinically reasonable, so a recall-on-N measurement is meaningful.
This is a one-class probe, not a 5-class accuracy claim, and it is labelled as
such everywhere it appears.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..preprocessing.signal_ops import preprocess_record_to_beats


@dataclass
class OODBeats:
    X: np.ndarray                      # [n_beats, input_length], no labels
    record_ids: np.ndarray             # provenance: which ecg_id each beat came from
    n_records_used: int
    n_records_attempted: int
    n_records_rejected: int
    rejection_reasons: Dict[str, int]
    label_status: str = "UNLABELED_AT_BEAT_LEVEL"
    rr: Optional[np.ndarray] = None    # [n, 8] RR features (detected R peaks) if with_rr

    def summary(self) -> Dict:
        return {
            "n_beats": int(self.X.shape[0]),
            "beat_length": int(self.X.shape[1]) if self.X.size else 0,
            "n_records_used": self.n_records_used,
            "n_records_attempted": self.n_records_attempted,
            "n_records_rejected": self.n_records_rejected,
            "rejection_reasons": self.rejection_reasons,
            "label_status": self.label_status,
            "note": ("Beat-level labels are deliberately absent. PTB-XL record-level "
                     "diagnoses must NOT be broadcast to individual beats."),
        }


def _lead_index(sig_names: List[str], want: str = "II") -> int:
    norm = [s.strip().upper() for s in sig_names]
    if want.upper() in norm:
        return norm.index(want.upper())
    for alt in ("MLII", "LEAD II", "II"):
        if alt in norm:
            return norm.index(alt)
    return 0  # documented fallback


def load_ptbxl_ood(ptbxl_info: Dict, ptbxl_verify: Dict, cfg,
                   max_records: Optional[int] = None,
                   beats_per_record: Optional[int] = None,
                   seed: int = 0,
                   restrict_ecg_ids: Optional[np.ndarray] = None,
                   with_rr: bool = False) -> OODBeats:
    """Extract mirror-compatible beats from PTB-XL waveforms. No beat labels.

    Dispatches on the packaging detected by `discover_ptbxl`.
    """
    if ptbxl_info.get("format", "csv_dat") != "csv_dat":
        return _load_ood_hea_mat(ptbxl_info, cfg, max_records, beats_per_record,
                                 seed, restrict_ecg_ids, with_rr=with_rr)
    return _load_ood_csv_dat(ptbxl_info, ptbxl_verify, cfg, max_records,
                             beats_per_record, seed, restrict_ecg_ids, with_rr=with_rr)


def _load_ood_hea_mat(ptbxl_info: Dict, cfg,
                      max_records: Optional[int] = None,
                      beats_per_record: Optional[int] = None,
                      seed: int = 0,
                      restrict_paths: Optional[Sequence] = None,
                      with_rr: bool = False) -> OODBeats:
    """CinC 2020 packaging: .hea header + .mat signal, no metadata CSV."""
    from .wfdb_mat import list_records, parse_header, read_signal

    paths = ([Path(p) for p in restrict_paths] if restrict_paths is not None
             else list_records(ptbxl_info["dir"]))
    if not paths:
        raise RuntimeError(f"No .hea records under {ptbxl_info['dir']}")

    max_records = max_records or cfg.data.ptbxl_ood_max_records
    beats_per_record = beats_per_record or cfg.data.ptbxl_ood_beats_per_record

    rng = np.random.default_rng(seed)
    if len(paths) > max_records:
        idx = rng.choice(len(paths), size=max_records, replace=False)
        paths = [paths[i] for i in sorted(idx)]

    X_list, rid_list, rr_list = [], [], []
    reasons = {"read_error": 0, "lead_missing": 0, "quality_or_too_few_beats": 0}
    used = 0
    want_lead = cfg.representation.ptbxl_lead

    for rec_i, p in enumerate(paths):
        try:
            hdr = parse_header(p)
            sig = read_signal(p, hdr)
        except Exception:  # noqa: BLE001
            reasons["read_error"] += 1
            continue
        if sig.ndim != 2 or sig.shape[1] == 0:
            reasons["lead_missing"] += 1
            continue
        li = _lead_index(hdr.sig_names, want_lead)
        beats = preprocess_record_to_beats(sig[:, li], float(hdr.fs), cfg,
                                           max_beats=beats_per_record, return_rr=with_rr)
        if with_rr:
            beats, rr_b = beats
            if beats.shape[0]:
                rr_list.append(rr_b)
        if beats.shape[0] == 0:
            reasons["quality_or_too_few_beats"] += 1
            continue
        X_list.append(beats)
        rid_list.append(np.full(beats.shape[0], rec_i, dtype=np.int64))
        used += 1

    if not X_list:
        raise RuntimeError(
            "No usable PTB-XL beats were extracted. Rejection breakdown: "
            f"{reasons}. Check lead selection, sampling rate, and R-peak detection.")

    return OODBeats(
        X=np.concatenate(X_list).astype(np.float32),
        record_ids=np.concatenate(rid_list),
        n_records_used=used,
        n_records_attempted=len(paths),
        n_records_rejected=len(paths) - used,
        rejection_reasons=reasons,
        rr=np.concatenate(rr_list).astype(np.float32) if with_rr else None,
    )


def _load_ood_csv_dat(ptbxl_info: Dict, ptbxl_verify: Dict, cfg,
                      max_records: Optional[int] = None,
                      beats_per_record: Optional[int] = None,
                      seed: int = 0,
                      restrict_ecg_ids: Optional[np.ndarray] = None,
                      with_rr: bool = False) -> OODBeats:
    """Standard PTB-XL release: ptbxl_database.csv + records100/records500."""
    import wfdb

    root = Path(ptbxl_info["dir"])
    meta = pd.read_csv(ptbxl_info["metadata_csv"], index_col="ecg_id")
    fname_col = ptbxl_verify["filename_column"]

    if restrict_ecg_ids is not None:
        meta = meta.loc[meta.index.intersection(np.asarray(restrict_ecg_ids))]

    max_records = max_records or cfg.data.ptbxl_ood_max_records
    beats_per_record = beats_per_record or cfg.data.ptbxl_ood_beats_per_record

    rng = np.random.default_rng(seed)
    idx = np.asarray(meta.index)
    if len(idx) > max_records:
        idx = rng.choice(idx, size=max_records, replace=False)
        idx.sort()

    X_list, rid_list, rr_list = [], [], []
    reasons = {"read_error": 0, "lead_missing": 0, "quality_or_too_few_beats": 0}
    used = 0

    for ecg_id in idx:
        rel = meta.at[ecg_id, fname_col]
        try:
            rec = wfdb.rdrecord(str(root / str(rel)))
        except Exception:  # noqa: BLE001
            reasons["read_error"] += 1
            continue
        sig = np.asarray(rec.p_signal, dtype=np.float64)
        if sig.ndim != 2 or sig.shape[1] == 0:
            reasons["lead_missing"] += 1
            continue
        li = _lead_index(list(rec.sig_name), cfg.representation.ptbxl_lead)
        beats = preprocess_record_to_beats(sig[:, li], float(rec.fs), cfg,
                                           max_beats=beats_per_record, return_rr=with_rr)
        if with_rr:
            beats, rr_b = beats
            if beats.shape[0]:
                rr_list.append(rr_b)
        if beats.shape[0] == 0:
            reasons["quality_or_too_few_beats"] += 1
            continue
        X_list.append(beats)
        rid_list.append(np.full(beats.shape[0], int(ecg_id), dtype=np.int64))
        used += 1

    if not X_list:
        raise RuntimeError(
            "No usable PTB-XL beats were extracted. Rejection breakdown: "
            f"{reasons}. Check lead selection, sampling rate, and R-peak detection."
        )

    return OODBeats(
        X=np.concatenate(X_list).astype(np.float32),
        record_ids=np.concatenate(rid_list),
        n_records_used=used,
        n_records_attempted=int(len(idx)),
        n_records_rejected=int(len(idx) - used),
        rejection_reasons=reasons,
        rr=np.concatenate(rr_list).astype(np.float32) if with_rr else None,
    )


def select_norm_only_records(ptbxl_info: Dict, min_likelihood: float = 100.0):
    """Records that are unambiguously normal, in whichever packaging is present.

    Standard release : ecg_ids whose scp_codes == {'NORM'} at full likelihood.
    CinC packaging   : .hea paths whose only `#Dx:` code is SNOMED sinus rhythm.

    Used for the restricted one-class probe described in the module docstring.
    Records with any additional statement are excluded, so "every beat is N" is a
    defensible assumption rather than a broadcast record-level diagnosis.
    """
    if ptbxl_info.get("format", "csv_dat") != "csv_dat":
        from .wfdb_mat import list_records, select_sinus_only_records
        return select_sinus_only_records(list_records(ptbxl_info["dir"]))

    meta = pd.read_csv(ptbxl_info["metadata_csv"], index_col="ecg_id")
    codes = meta["scp_codes"].apply(ast.literal_eval)
    keep = codes.apply(
        lambda d: set(d.keys()) == {"NORM"} and float(d.get("NORM", 0)) >= min_likelihood
    )
    return np.asarray(meta.index[keep])


def load_ptbxl_norm_probe(ptbxl_info: Dict, ptbxl_verify: Dict, cfg,
                          max_records: int = 500, seed: int = 0,
                          exclude: Optional[Sequence] = None
                          ) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Restricted supervised probe: NORM-only records -> all beats assumed class N.

    Returns (X, y_all_zeros, provenance). Report as sensitivity-on-N only.
    """
    ids = select_norm_only_records(ptbxl_info)
    if exclude is not None and len(exclude):
        # Make this draw disjoint from records already used elsewhere (e.g. the
        # unlabelled OOD sample or another probe), so analyses never share records.
        excl = {str(Path(e).stem) if not isinstance(e, (int, np.integer)) else e for e in exclude}
        ids = [i for i in ids if (Path(i).stem if not isinstance(i, (int, np.integer)) else i) not in excl]
    if len(ids) == 0:
        raise RuntimeError(
            "No unambiguously-normal PTB-XL records found. For the CinC packaging "
            "check the Dx histogram in the verification report and confirm the "
            "SNOMED code for sinus rhythm in src/data/wfdb_mat.py.")
    if ptbxl_info.get("format", "csv_dat") != "csv_dat":
        ood = _load_ood_hea_mat(ptbxl_info, cfg, max_records=max_records,
                                seed=seed, restrict_paths=ids)
    else:
        ood = load_ptbxl_ood(ptbxl_info, ptbxl_verify, cfg, max_records=max_records,
                             seed=seed, restrict_ecg_ids=ids)
    y = np.zeros(ood.X.shape[0], dtype=np.int64)  # class index 0 == 'N'
    prov = {
        "n_normal_only_records_available": int(len(ids)),
        "packaging": ptbxl_info.get("format", "csv_dat"),
        "n_records_used": ood.n_records_used,
        "n_beats": int(ood.X.shape[0]),
        "assumption": ("Records whose sole diagnostic statement is normal sinus "
                       "rhythm are assumed to contain only class-N beats."),
        "valid_claim": "Class-N sensitivity under domain shift.",
        "invalid_claim": "Multi-class accuracy on PTB-XL. Do not report one.",
    }
    return ood.X, y, prov
