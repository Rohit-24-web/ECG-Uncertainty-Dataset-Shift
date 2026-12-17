"""Part IV: RR-interval models for the inter-patient (DS1/DS2) problem, and a control
experiment for the preprocessing confound.

  prepare_ds12_rr        the SAME DS1/DS2 split as section 36, with 8 RR features per beat
  external_rr_sets       INCART / SVDB / PTB-XL beats with RR, identical waveforms to Part II
  select_by_validation   pre-registered choice among the RR arms, on DS1 validation only
  preprocessing_control  can detectors tell Kaggle MIT-BIH beats from the SAME MIT-BIH
                         recordings passed through this project's pipeline?

Test-set discipline: DS2 has already been used in section 36. To avoid fitting design
choices to it, the candidate arms are fixed in advance (waveform-only, +RR, +RR with focal
loss, Kachuee+RR), hyper-parameters are chosen on DS1 validation, the "selected" model is
the arm with the best mean DS1-validation macro-F1, and EVERY arm is reported on DS2.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from experiments.round2 import _atomic_json, ds12_cfg, prepare_ds12
from src.data.mitbih import ECGData, SplitInfo
from src.data.rr_features import N_RR, RRScaler, append_rr

# Candidates for the pre-registered selection (all RR-informed arms; the null control is not one)
RR_LABELS = ("ResNet1D+RR-DS12", "ResNet1D+RR+focal-DS12", "Kachuee2018+RR-DS12",
             "ResNet1D+RR(wave-hp)-DS12", "Kachuee2018+RR(wave-hp)-DS12")


def null_rr(ds_rr):
    """Control: identical inputs with the RR columns set to 0 (= the training mean after
    scaling), so the model has the fusion layers but no RR information."""
    import copy
    d = copy.deepcopy(ds_rr)
    for s in ("train", "val", "test"):
        getattr(d, f"X_{s}")[:, -N_RR:] = 0.0
    d.split_info.caveat += " CONTROL: RR columns set to zero."
    return d


def rr_cfg(cfg):
    c = ds12_cfg(cfg)
    c.rr = {"n_features": N_RR, "hidden": 32}
    return c


# --------------------------------------------------------------------------- #
# DS1 / DS2 with RR
# --------------------------------------------------------------------------- #
def _record_rr(db_dir: Path, rid: str, cfg, cache: Path, wave_cache: Path):
    from src.data.beat_annotated import load_annotated
    f = cache / f"{rid}.npz"
    if f.exists():
        z = np.load(f)
        return z["X"], z["y"], z["rr"]
    bs = load_annotated(db_dir, "mitdb", cfg, records=[rid], with_rr=True)
    w = wave_cache / f"{rid}.npz"
    if w.exists():
        # The RR beats must be exactly the beats section 36 used, in the same order.
        z = np.load(w)
        if not (np.array_equal(z["X"], bs.X) and np.array_equal(z["y"], bs.y)):
            raise RuntimeError(f"record {rid}: RR extraction does not reproduce the "
                               f"section-36 beats - refusing to mix them")
    np.savez_compressed(f, X=bs.X.astype(np.float32), y=bs.y.astype(np.int64),
                        rr=bs.rr.astype(np.float32))
    return bs.X, bs.y, bs.rr


def prepare_ds12_rr(cfg, io, data_root, work_dir, allow_download: bool = True,
                    verbose: bool = True):
    """Returns (ds_wave, ds_rr, scaler, summary); (None, None, None, summary) if the raw
    MIT-BIH records are not available. ds_rr.X has 187 + 8 columns."""
    from src.data.beat_annotated import DS1, DS2  # noqa: F401
    ds, summ = prepare_ds12(cfg, io, data_root, work_dir, allow_download=allow_download,
                            verbose=verbose)
    if ds is None:
        return None, None, None, summ
    cache = io.cache / "ds12_rr"
    cache.mkdir(parents=True, exist_ok=True)
    recs = {k: summ[f"{k}_records"] for k in ("train", "val", "test")}
    beats = {r: _record_rr(Path(summ["directory"]), r, cfg, cache, io.cache / "ds12")
             for k in recs for r in recs[k]}

    def stack(rs):
        X = np.concatenate([beats[r][0] for r in rs])
        y = np.concatenate([beats[r][1] for r in rs])
        rr = np.concatenate([beats[r][2] for r in rs])
        rec = np.concatenate([[r] * len(beats[r][1]) for r in rs])
        k = y < 4
        return X[k], y[k], rr[k], rec[k]

    (Xtr, ytr, rtr, _), (Xva, yva, rva, _), (Xte, yte, rte, rec_te) = (
        stack(recs["train"]), stack(recs["val"]), stack(recs["test"]))
    # Same beats, same order, same labels as the waveform-only DS1/DS2 data
    for a, b, nm in ((Xtr, ds.X_train, "train"), (Xva, ds.X_val, "val"), (Xte, ds.X_test, "test")):
        if not np.array_equal(a, b):
            raise RuntimeError(f"DS1/DS2 {nm}: RR beats differ from section 36")
    scaler = RRScaler().fit(rtr)
    info = SplitInfo("de_chazal_DS1_DS2_interpatient_with_RR", True, len(ytr), len(yva),
                     len(yte), ds.split_info.val_fraction, ds.split_info.seed,
                     ds.split_info.source,
                     ds.split_info.caveat + " Inputs: 187-sample beat + 8 RR features "
                     "(scaler fitted on DS1 training records only).")
    ds_rr = ECGData(append_rr(Xtr, rtr, scaler), ytr, append_rr(Xva, rva, scaler), yva,
                    append_rr(Xte, rte, scaler), yte, info)
    ds_rr.record_test = rec_te
    ds_rr.rr_raw = {"train": rtr, "val": rva, "test": rte}
    _atomic_json(scaler.to_dict(), io.path("logs", "ds12_rr_scaler.json"))
    rr_by_class = {c: {k: np.round(v[y == i].mean(0), 3).tolist()
                       for k, v, y in (("train", rtr, ytr), ("test", rte, yte))}
                   for i, c in enumerate(["N", "S", "V", "F"])}
    summ = dict(summ, rr_status="READY", rr_features_mean_by_class=rr_by_class)
    _atomic_json(summ, io.path("logs", "ds12_rr_summary.json"))
    if verbose:
        print("RR features ready (scaler fitted on DS1 train only). Mean pre_RR/avg_RR "
              "by class on DS1 train: " + ", ".join(
                  f"{c} {rr_by_class[c]['train'][4]:.2f}" for c in rr_by_class))
    return ds, ds_rr, scaler, summ


# --------------------------------------------------------------------------- #
# External sets with RR
# --------------------------------------------------------------------------- #
def external_rr_sets(annotated: Optional[Dict], cfg, io, scaler: RRScaler,
                     max_beats_per_record: Optional[int], ptbxl: Optional[Dict] = None,
                     verbose: bool = True) -> Tuple[Dict, Dict, Dict]:
    """INCART / SVDB (reference beat positions) and PTB-XL (detected R peaks) with RR.

    Waveforms are re-extracted with the same arguments section 27 used and checked
    against its cache, so the RR models see exactly the beats the other models saw.
    Returns (beat_sets_rr_4class, detector_sets_rr, report).
    """
    from src.data.beat_annotated import load_annotated
    report, beat_sets, det_sets = {}, {}, {}
    for db, st in ((annotated or {}).get("sources") or {}).items():
        if not getattr(st, "usable", False):
            report[db] = "not available"
            continue
        prog = json.loads(io.path("logs", f"annotated_progress_{db}.json").read_text()) \
            if io.path("logs", f"annotated_progress_{db}.json").exists() else {}
        recs = sorted(prog.get("completed") or [])
        cache = io.cache / "annotated_rr" / db
        cache.mkdir(parents=True, exist_ok=True)
        X, y, rr, rec, mismatch = [], [], [], [], []
        for r in recs:
            f = cache / f"{r}.npz"
            if f.exists():
                z = np.load(f)
                xb, yb, rb = z["X"], z["y"], z["rr"]
            else:
                bs = load_annotated(st.directory, db, cfg, records=[r],
                                    max_beats_per_record=max_beats_per_record, with_rr=True)
                xb, yb, rb = bs.X, bs.y, bs.rr
                ref = io.cache / "annotated" / db / f"{r}.npz"
                if ref.exists() and not np.array_equal(np.load(ref)["X"], xb):
                    mismatch.append(r)
                    continue
                np.savez_compressed(f, X=xb.astype(np.float32), y=yb, rr=rb.astype(np.float32))
            X.append(xb); y.append(yb); rr.append(rb); rec.append(np.full(len(yb), f"{db}:{r}"))
        if not X:
            report[db] = f"no records with RR (mismatched: {mismatch})"
            continue
        X, y, rr, rec = np.concatenate(X), np.concatenate(y), np.concatenate(rr), np.concatenate(rec)
        k = y < 4
        Xa = append_rr(X[k], rr[k], scaler)
        beat_sets[db] = SimpleNamespace(X=Xa, y=y[k], record=rec[k], rr_raw=rr[k])
        det_sets[db] = (Xa, y[k], rec[k])
        report[db] = {"beats": int(k.sum()), "records": len(set(rec[k].tolist())),
                      "records_skipped_for_mismatch": mismatch}
        if verbose:
            print(f"  {db}: {int(k.sum())} beats with RR from {len(recs) - len(mismatch)} records")
    if ptbxl:
        try:
            from src.data.ptbxl import load_ptbxl_ood
            o = load_ptbxl_ood(ptbxl["paths"], ptbxl["verify"], cfg, seed=ptbxl["seed"],
                               with_rr=True)
            if ptbxl.get("X_ref") is not None and not np.array_equal(o.X, ptbxl["X_ref"]):
                report["PTB-XL"] = "RR extraction did not reproduce the section 7 beats - skipped"
            else:
                det_sets["PTB-XL"] = (append_rr(o.X, o.rr, scaler), None, o.record_ids)
                report["PTB-XL"] = {"beats": int(len(o.X)), "rr_source": "detected R peaks"}
                if verbose:
                    print(f"  PTB-XL: {len(o.X)} beats with RR (detected R peaks)")
        except Exception as exc:  # noqa: BLE001
            report["PTB-XL"] = f"failed: {exc!r}"
    _atomic_json(report, io.path("logs", "external_rr_sets.json"))
    return beat_sets, det_sets, report


# --------------------------------------------------------------------------- #
# selection and summaries
# --------------------------------------------------------------------------- #
def val_scores(rows: List[Dict], io) -> pd.DataFrame:
    rec = []
    for r in rows:
        res = io.load_json("logs", f"{r['experiment_id']}_result.json") or {}
        rec.append({"label": r["label"], "seed": r["seed"],
                    "val_macro_f1": (res.get("training") or {}).get("best_val_macro_f1"),
                    "test_macro_f1": r.get("macro_f1")})
    return pd.DataFrame(rec)


def select_by_validation(rows: List[Dict], io, candidates: Sequence[str] = RR_LABELS) -> Dict:
    """Pre-registered rule: the candidate with the highest mean DS1-validation macro-F1.
    DS2 numbers are recorded next to it but play no part in the choice."""
    v = val_scores([r for r in rows if r["label"] in candidates], io)
    if v.empty:
        return {}
    g = v.groupby("label")[["val_macro_f1", "test_macro_f1"]].mean()
    best = g["val_macro_f1"].idxmax()
    out = {"rule": "highest mean DS1-validation macro-F1 among " + ", ".join(candidates),
           "selected": best, "val_macro_f1": g.round(4)["val_macro_f1"].to_dict(),
           "ds2_macro_f1_reported_not_used": g.round(4)["test_macro_f1"].to_dict()}
    _atomic_json(out, io.path("logs", "rr_model_selection.json"))
    return out


# --------------------------------------------------------------------------- #
# preprocessing control
# --------------------------------------------------------------------------- #
def preprocessing_control(main_rows: List[Dict], data, cfg, io, device,
                          per_record: int = 1000, n_boot: int = 1000,
                          deadline: Optional[float] = None, seed: int = 0) -> Dict:
    """Is part of the intra-patient 'shift detection' just preprocessing?

    External set = the SAME MIT-BIH recordings (all 44 DS1+DS2 records) passed through
    this project's own pipeline, i.e. the pipeline every external dataset went through.
    In-distribution reference = the Kaggle MIT-BIH test beats, as in section 26. Same
    patients, same database: a detector that separates them is responding to how the beats
    were preprocessed, not to a new dataset. Also reports raw-space nearest-neighbour
    distance to the Kaggle training beats.
    """
    from experiments.revision_detectors import run_detector_benchmark
    from experiments.revision_extra import nn_distance
    import torch
    files = sorted((io.cache / "ds12").glob("*.npz"))
    if not files:
        return {"status": "SKIPPED", "reason": "no raw MIT-BIH beats cached (section 36)"}
    rng = np.random.default_rng(seed)
    X, y, rec = [], [], []
    for f in files:
        z = np.load(f)
        idx = np.arange(len(z["y"]))
        if per_record and len(idx) > per_record:
            idx = np.sort(rng.choice(idx, per_record, replace=False))
        X.append(z["X"][idx]); y.append(z["y"][idx]); rec.append(np.full(len(idx), f.stem))
    X, y, rec = np.concatenate(X), np.concatenate(y), np.concatenate(rec)
    name = "MIT-BIH via project pipeline (same patients)"
    df = run_detector_benchmark(main_rows, data, {name: (X, y, rec)}, cfg, io, device,
                                n_boot=n_boot, deadline=deadline,
                                table_prefix="round3_preprocessing_control")
    dev = device if isinstance(device, torch.device) else torch.device(device)
    sub = rng.choice(len(data.X_test), min(len(data.X_test), len(X)), replace=False)
    dist = {"Kaggle MIT-BIH test -> Kaggle train": nn_distance(data.X_test[sub], data.X_train, dev),
            "same records, project pipeline -> Kaggle train": nn_distance(X, data.X_train, dev)}
    d = pd.DataFrame([{"set": k, "n": len(v), "median_nn_distance": float(np.median(v)),
                       "p90_nn_distance": float(np.percentile(v, 90))} for k, v in dist.items()])
    d.to_csv(io.path("tables", "round3_preprocessing_control_nn_distance.csv"), index=False)
    return {"status": "COMPLETE" if df.attrs.get("complete") else "PARTIAL",
            "n_beats": int(len(X)), "n_records": int(len(files)), "detectors": df, "distance": d}
