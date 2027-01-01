"""Dataset discovery and verification.

Nothing downstream may hard-code a filename. This module inspects the actual
filesystem, reports what is there, and fails loudly when a required asset
(specifically: PTB-XL waveform files) is absent.
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# On Kaggle datasets live under /kaggle/input. On any other machine set ECG_DATA_ROOT
# (the notebook passes its DATA_ROOT explicitly as well).
KAGGLE_INPUT = Path(os.environ.get("ECG_DATA_ROOT", "/kaggle/input"))


class DatasetNotFoundError(RuntimeError):
    pass


class WaveformsMissingError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Generic inspection
# --------------------------------------------------------------------------- #
def scan_tree(root: str | Path, max_depth: int = 3, max_entries: int = 40) -> Dict:
    """Return a structural summary of a directory: extensions, counts, sample names."""
    root = Path(root)
    if not root.exists():
        raise DatasetNotFoundError(f"{root} does not exist")
    ext_counter: Counter = Counter()
    total_bytes = 0
    samples: List[str] = []
    n_files = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth > max_depth:
            continue
        for fn in filenames:
            n_files += 1
            ext = Path(fn).suffix.lower() or "<noext>"
            ext_counter[ext] += 1
            if len(samples) < max_entries:
                samples.append(str(Path(dirpath).relative_to(root) / fn))
            try:
                total_bytes += os.path.getsize(Path(dirpath) / fn)
            except OSError:
                pass
    return {
        "root": str(root),
        "n_files": n_files,
        "extensions": dict(ext_counter.most_common()),
        "total_size_gb": round(total_bytes / 1e9, 3),
        "sample_files": samples,
    }


def list_input_datasets(input_root: str | Path = KAGGLE_INPUT) -> List[str]:
    input_root = Path(input_root)
    if not input_root.exists():
        return []
    return sorted(p.name for p in input_root.iterdir() if p.is_dir())


def _find_files(root: Path, pattern: str, limit: Optional[int] = None) -> List[Path]:
    out = []
    for p in root.rglob(pattern):
        out.append(p)
        if limit and len(out) >= limit:
            break
    return out


_BEAT_DB_HINTS = ("mitdb", "mit-bih", "mitbih", "incart", "svdb", "supraventricular",
                  "physionet")


def _ptbxl_hea_dir(input_root: Path, max_depth: int = 6) -> Optional[Path]:
    """The folder most likely to hold PTB-XL in .hea + signal-file form.

    Excluded: folders that contain .atr beat annotations (MIT-BIH / INCART / SVDB have
    them, PTB-XL does not) or whose path names one of those databases. Preferred: a path
    containing 'ptb', then .mat signal files, then CinC '#Dx:' header lines, then size.
    """
    best, best_key = None, None
    root_depth = len(Path(input_root).parts)
    for dirpath, dirnames, filenames in os.walk(input_root):
        d = Path(dirpath)
        if len(d.parts) - root_depth >= max_depth:
            dirnames[:] = []
        heas = [f for f in filenames if f.endswith(".hea")]
        if not heas:
            continue
        low = str(d).lower()
        if any(f.endswith(".atr") for f in filenames):
            continue
        if any(h in low for h in _BEAT_DB_HINTS) and "ptb" not in low:
            continue
        has_mat = any(f.endswith(".mat") for f in filenames)
        try:
            has_dx = "#dx" in (d / heas[0]).read_text(errors="ignore").lower()
        except OSError:
            has_dx = False
        key = ("ptb" in low, has_mat, has_dx, len(heas))
        if best_key is None or key > best_key:
            best, best_key = d, key
    if best is None:
        return None
    # records are often split into sub-folders; use the common parent holding them
    parent = best.parent
    if "ptb" in str(parent).lower() and sum(1 for _ in parent.glob("*/*.hea")) > len(list(best.glob("*.hea"))):
        return parent
    return best


# --------------------------------------------------------------------------- #
# MIT-BIH (Kaggle "heartbeat" mirror)
# --------------------------------------------------------------------------- #
def discover_mitbih(input_root: str | Path = KAGGLE_INPUT) -> Dict:
    """Locate mitbih_train.csv / mitbih_test.csv anywhere under input_root."""
    input_root = Path(input_root)
    if not input_root.exists():
        raise DatasetNotFoundError(
            f"{input_root} does not exist. On Kaggle, attach the dataset "
            "'shayanfazeli/heartbeat' via 'Add Data'."
        )
    train = _find_files(input_root, "mitbih_train.csv", limit=1)
    test = _find_files(input_root, "mitbih_test.csv", limit=1)
    if not train or not test:
        found = [p.name for p in _find_files(input_root, "*.csv", limit=25)]
        raise DatasetNotFoundError(
            "Could not find mitbih_train.csv / mitbih_test.csv.\n"
            f"CSV files found under {input_root}: {found}\n"
            "Attach https://www.kaggle.com/datasets/shayanfazeli/heartbeat"
        )
    return {"train_csv": str(train[0]), "test_csv": str(test[0]),
            "dir": str(train[0].parent)}


def verify_mitbih(paths: Dict, class_names: List[str]) -> Dict:
    """Read the CSVs and report what they ACTUALLY contain. No assumptions."""
    tr = pd.read_csv(paths["train_csv"], header=None)
    te = pd.read_csv(paths["test_csv"], header=None)

    n_cols = tr.shape[1]
    n_features = n_cols - 1
    y_tr = tr.iloc[:, -1].values
    y_te = te.iloc[:, -1].values
    X_tr = tr.iloc[:, :-1].values

    labels = sorted(set(np.unique(y_tr)) | set(np.unique(y_te)))
    report = {
        "train_rows": int(tr.shape[0]),
        "test_rows": int(te.shape[0]),
        "n_columns": int(n_cols),
        "inferred_signal_length": int(n_features),
        "label_column_index": int(n_cols - 1),
        "unique_labels": [float(v) for v in labels],
        "n_classes_observed": len(labels),
        "train_class_counts": {int(k): int(v) for k, v in
                               zip(*np.unique(y_tr.astype(int), return_counts=True))},
        "test_class_counts": {int(k): int(v) for k, v in
                              zip(*np.unique(y_te.astype(int), return_counts=True))},
        "value_min": float(np.nanmin(X_tr)),
        "value_max": float(np.nanmax(X_tr)),
        "n_nan": int(np.isnan(X_tr).sum()),
        "n_inf": int(np.isinf(X_tr).sum()),
        "patient_id_column_present": False,
        "pre_segmented": True,
        "trailing_zero_padding_detected": bool((X_tr[:, -1] == 0).mean() > 0.5),
    }

    # Hard validation
    problems = []
    if report["n_classes_observed"] != len(class_names):
        problems.append(
            f"Expected {len(class_names)} classes {class_names}, observed "
            f"{report['n_classes_observed']}: {report['unique_labels']}"
        )
    if report["value_min"] < -1e-6 or report["value_max"] > 1.0 + 1e-6:
        problems.append(
            f"Signal values outside [0,1] (min={report['value_min']}, "
            f"max={report['value_max']}); the mirror is normally min-max scaled. "
            "Re-check normalization assumptions in preprocessing."
        )
    if report["n_nan"] or report["n_inf"]:
        problems.append("NaN/Inf present in MIT-BIH signals.")
    report["problems"] = problems

    # Label-order provenance note (this mirror's encoding is 0..4 -> N,S,V,F,Q)
    report["label_encoding_note"] = (
        "The Kachuee et al. (2018) mirror encodes 0=N, 1=S, 2=V, 3=F, 4=Q under the "
        "AAMI EC57 5-class reduction. This is verified indirectly here by class "
        "frequency ordering (class 0 must dominate at ~80-83%); confirm against the "
        "dataset description before publication."
    )
    tot = sum(report["train_class_counts"].values())
    frac0 = report["train_class_counts"].get(0, 0) / max(tot, 1)
    report["class0_fraction"] = round(frac0, 4)
    report["label_order_consistent_with_AAMI"] = bool(0.70 < frac0 < 0.92)
    if not report["label_order_consistent_with_AAMI"]:
        problems.append(
            f"Class 0 fraction is {frac0:.3f}; expected ~0.83 for AAMI 'N'. "
            "The label encoding may differ from the assumed 0=N,1=S,2=V,3=F,4=Q. "
            "Verify before training."
        )
    return report


# --------------------------------------------------------------------------- #
# PTB-XL
# --------------------------------------------------------------------------- #
def discover_ptbxl(input_root: str | Path = KAGGLE_INPUT) -> Dict:
    """Locate PTB-XL and determine whether WAVEFORMS are actually present.

    Two packagings are supported:

    format="csv_dat"  the standard PhysioNet/Kaggle PTB-XL release:
                      ptbxl_database.csv + scp_statements.csv + records100/500
                      with .dat signal files.

    format="hea_mat"  the PhysioNet/CinC 2020 repackaging: one .hea header and
                      one .mat signal file per record, NO metadata CSV. Record
                      diagnoses live in the headers as `#Dx:` SNOMED-CT codes.

    Raises WaveformsMissingError only when neither layout yields waveforms.
    """
    input_root = Path(input_root)

    # ---- layout 1: standard release ------------------------------------- #
    meta = _find_files(input_root, "ptbxl_database.csv", limit=1)
    if meta:
        ptbxl_dir = meta[0].parent
        scp = _find_files(input_root, "scp_statements.csv", limit=1)
        hea = _find_files(ptbxl_dir, "*.hea", limit=5)
        dat = _find_files(ptbxl_dir, "*.dat", limit=5)
        info = {
            "format": "csv_dat",
            "dir": str(ptbxl_dir),
            "metadata_csv": str(meta[0]),
            "scp_statements_csv": str(scp[0]) if scp else None,
            "has_records100": (ptbxl_dir / "records100").exists(),
            "has_records500": (ptbxl_dir / "records500").exists(),
            "n_hea_sample": len(hea),
            "n_dat_sample": len(dat),
            "waveforms_available": bool(hea and dat),
            "example_record": str(hea[0].with_suffix("")) if hea else None,
        }
        if info["waveforms_available"]:
            return info
        # fall through and try the .hea/.mat layout before giving up

    # ---- layout 2: CinC 2020 .hea + .mat -------------------------------- #
    # The data folder can also hold beat-annotated WFDB databases (MIT-BIH, INCART, SVDB,
    # e.g. the pipeline's own data/physionet downloads). Taking "the first .hea found"
    # could then pick one of those as PTB-XL, so candidate folders are ranked instead.
    rec_dir = (Path(os.environ["ECG_PTBXL_DIR"]) if os.environ.get("ECG_PTBXL_DIR")
               else _ptbxl_hea_dir(input_root))
    hea_all = _find_files(rec_dir, "*.hea", limit=3) if rec_dir is not None else []
    if hea_all:
        mats = _find_files(rec_dir, "*.mat", limit=3)
        dats = _find_files(rec_dir, "*.dat", limit=3)
        if mats or dats:
            n_hea = sum(1 for _ in rec_dir.rglob("*.hea"))
            return {
                "format": "hea_mat" if mats else "hea_dat",
                "dir": str(rec_dir),
                "metadata_csv": None,
                "scp_statements_csv": None,
                "has_records100": False,
                "has_records500": False,
                "n_records_on_disk": n_hea,
                "n_hea_sample": len(hea_all),
                "n_mat_sample": len(mats),
                "waveforms_available": True,
                "example_record": str(hea_all[0]),
                "label_source": (
                    "SNOMED-CT codes in each header's `#Dx:` line - no metadata CSV. "
                    "Codes are record-level and must NOT be broadcast to beats."),
            }

    raise WaveformsMissingError(
        "ERROR: PTB-XL waveform files were not found.\n"
        f"  Searched under: {input_root}\n"
        f"  ptbxl_database.csv found: {bool(meta)}   .hea files found: {len(hea_all)}\n"
        "Neither the standard release (ptbxl_database.csv + records100/records500 "
        "with .dat files) nor the CinC 2020 packaging (.hea + .mat per record) "
        "was detected.\n"
        "Metadata-only PTB-XL data cannot be used for waveform OOD evaluation.\n"
        "Attach a PTB-XL source containing waveform files."
    )


def _verify_ptbxl_hea_mat(info: Dict, max_probe: int = 20) -> Dict:
    """Probe records in the CinC 2020 .hea/.mat packaging."""
    from .wfdb_mat import list_records, parse_header, read_signal, scan_dx_codes

    paths = list_records(info["dir"])
    if not paths:
        raise WaveformsMissingError(f"No .hea files under {info['dir']}")

    probes, failures = [], []
    for p in paths[:max_probe]:
        try:
            hdr = parse_header(p)
            sig = read_signal(p, hdr)
            probes.append({
                "name": hdr.name, "fs": int(hdr.fs), "n_leads": int(sig.shape[1]),
                "n_samples": int(sig.shape[0]), "lead_names": hdr.sig_names,
                "finite": bool(np.isfinite(sig).all()),
                "dx_codes": hdr.dx_codes,
            })
        except Exception as exc:  # noqa: BLE001
            failures.append({"record": p.stem, "error": repr(exc)})

    if not probes:
        raise WaveformsMissingError(
            f"PTB-XL .hea files were listed but none could be read.\n"
            f"First failures: {failures[:3]}")

    leads_set = {tuple(p["lead_names"]) for p in probes}
    # Dx histogram over a larger sample so the mapping can be checked empirically
    dx_hist = scan_dx_codes(paths, max_scan=min(len(paths), 3000))
    return {
        "format": info["format"],
        "n_records_total": len(paths),
        "filename_column": None,
        "records_dir": info["dir"],
        "sampling_rates_observed": sorted({p["fs"] for p in probes}),
        "n_leads_observed": sorted({p["n_leads"] for p in probes}),
        "record_length_samples": sorted({p["n_samples"] for p in probes}),
        "lead_names": list(next(iter(leads_set))),
        "consistent_lead_naming": len(leads_set) == 1,
        "all_finite_in_probe": all(p["finite"] for p in probes),
        "n_probed": len(probes),
        "n_probe_failures": len(failures),
        "probe_failures": failures[:5],
        "patient_id_column_present": False,
        "dx_code_histogram_top20": dict(list(dx_hist.items())[:20]),
        "n_distinct_dx_codes": len(dx_hist),
        "dx_scan_size": min(len(paths), 3000),
        "label_note": ("Dx codes are SNOMED-CT and record-level. Verify the code "
                       "meanings against the dataset documentation before using "
                       "SNOMED_LABELS in src/data/wfdb_mat.py."),
    }


def verify_ptbxl(info: Dict, max_probe: int = 20) -> Dict:
    """Probe a handful of real records: sampling rate, leads, length, finiteness."""
    if info.get("format", "csv_dat") != "csv_dat":
        return _verify_ptbxl_hea_mat(info, max_probe)

    try:
        import wfdb
    except ImportError as e:
        raise ImportError("wfdb is required for PTB-XL. Run: pip install wfdb -q") from e

    meta = pd.read_csv(info["metadata_csv"], index_col="ecg_id")
    rate_dir = "records100" if info["has_records100"] else "records500"
    fname_col = "filename_lr" if rate_dir == "records100" else "filename_hr"
    if fname_col not in meta.columns:
        fname_col = [c for c in meta.columns if c.startswith("filename")][0]

    root = Path(info["dir"])
    probes, failures = [], []
    for ecg_id, row in meta.head(max_probe).iterrows():
        rec_path = root / str(row[fname_col])
        try:
            rec = wfdb.rdrecord(str(rec_path))
            sig = np.asarray(rec.p_signal)
            probes.append({
                "ecg_id": int(ecg_id),
                "fs": int(rec.fs),
                "n_leads": int(sig.shape[1]),
                "n_samples": int(sig.shape[0]),
                "lead_names": list(rec.sig_name),
                "finite": bool(np.isfinite(sig).all()),
            })
        except Exception as exc:  # noqa: BLE001 - we want the message surfaced
            failures.append({"ecg_id": int(ecg_id), "error": repr(exc)})

    if not probes:
        raise WaveformsMissingError(
            "PTB-XL header/data files were listed but none could be read.\n"
            f"First failures: {failures[:3]}"
        )

    fs_set = sorted({p["fs"] for p in probes})
    leads_set = {tuple(p["lead_names"]) for p in probes}
    return {
        "n_records_total": int(len(meta)),
        "filename_column": fname_col,
        "records_dir": rate_dir,
        "sampling_rates_observed": fs_set,
        "n_leads_observed": sorted({p["n_leads"] for p in probes}),
        "record_length_samples": sorted({p["n_samples"] for p in probes}),
        "lead_names": list(next(iter(leads_set))),
        "consistent_lead_naming": len(leads_set) == 1,
        "all_finite_in_probe": all(p["finite"] for p in probes),
        "n_probed": len(probes),
        "n_probe_failures": len(failures),
        "probe_failures": failures[:5],
        "patient_id_column_present": "patient_id" in meta.columns,
    }


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run_discovery(cfg, input_root: str | Path = KAGGLE_INPUT, require_ptbxl: bool = True) -> Dict:
    """Full discovery + verification. Returns a report dict; prints a summary."""
    report: Dict = {"attached_datasets": list_input_datasets(input_root)}
    print("Attached datasets:", report["attached_datasets"] or "(none)")

    # MIT-BIH: required
    mit_paths = discover_mitbih(input_root)
    report["mitbih_paths"] = mit_paths
    report["mitbih"] = verify_mitbih(mit_paths, list(cfg.data.class_names))
    print(f"\nMIT-BIH  dir={mit_paths['dir']}")
    print(f"  train={report['mitbih']['train_rows']}  test={report['mitbih']['test_rows']}"
          f"  length={report['mitbih']['inferred_signal_length']}"
          f"  classes={report['mitbih']['unique_labels']}")
    print(f"  train class counts: {report['mitbih']['train_class_counts']}")
    for p in report["mitbih"]["problems"]:
        print(f"  [WARN] {p}")

    # PTB-XL: required for the OOD arm, optional for the ID-only arm
    try:
        pt_info = discover_ptbxl(input_root)
        report["ptbxl_paths"] = pt_info
        report["ptbxl"] = verify_ptbxl(pt_info)
        print(f"\nPTB-XL   dir={pt_info['dir']}  waveforms=YES")
        print(f"  records={report['ptbxl']['n_records_total']}"
              f"  fs={report['ptbxl']['sampling_rates_observed']}"
              f"  leads={report['ptbxl']['n_leads_observed']}")
        report["ptbxl_available"] = True
    except (DatasetNotFoundError, WaveformsMissingError, ImportError) as exc:
        report["ptbxl_available"] = False
        report["ptbxl_error"] = str(exc)
        print(f"\nPTB-XL   UNAVAILABLE\n{exc}")
        if require_ptbxl:
            raise
    return report
