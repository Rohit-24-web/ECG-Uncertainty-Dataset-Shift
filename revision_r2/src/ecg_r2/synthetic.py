"""Synthetic WFDB databases and synthetic R1 artefacts for tests and the smoke run.

The signals are simple sums of Gaussian waves (P, QRS, T) with patient-specific morphology,
RR variability, premature S and V beats, fusion beats, baseline wander and noise. They are
NOT ECG data and no result obtained on them means anything clinically; they exist only to
exercise the code paths (WFDB reading, annotation handling, matching, segmentation, training,
statistics, reporting) end to end.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .constants import DS1, DS2, INCART_OFFICIAL_PATIENT_RECORDS

SYMS = {"N": "N", "S": "A", "V": "V", "F": "F"}


def _beats(duration_s: float, rng, p=(0.80, 0.08, 0.08, 0.04), base_rr: float = 0.8):
    t, out = 0.6, []
    while t < duration_s - 1.0:
        c = rng.choice(4, p=p)
        rr = base_rr * rng.normal(1.0, 0.04)
        if c in (1, 2):
            rr *= 0.68
        t += rr
        if t < duration_s - 1.0:
            out.append((t, "NSVF"[c]))
    return out


def _signal(beats, fs, duration_s, rng, morph):
    n = int(duration_s * fs)
    tt = np.arange(n) / fs
    sig = 0.08 * np.sin(2 * np.pi * 0.25 * tt + rng.uniform(0, 6)) + rng.normal(0, morph["noise"], n)

    def g(c, w, a):
        lo, hi = max(0, int((c - 5 * w) * fs)), min(n, int((c + 5 * w) * fs) + 1)
        x = tt[lo:hi]
        sig[lo:hi] += a * np.exp(-0.5 * ((x - c) / w) ** 2)

    for t, c in beats:
        if c == "V":
            g(t, 0.045 * morph["qrs_w"], -1.1 * morph["r"])
            g(t + 0.28, 0.07, 0.5)
        else:
            if c != "F":
                g(t - 0.16, 0.03, 0.12 * morph["p"] * (0.4 if c == "S" else 1.0))
            g(t, 0.012 * morph["qrs_w"] * (1.6 if c == "F" else 1.0), morph["r"])
            g(t + 0.03, 0.01, -0.15)
            g(t + 0.25, 0.05, 0.25 * morph["t"])
    return sig


def write_record(d: Path, name: str, fs: float, duration_s: float, rng, leads: List[str],
                 comments: Optional[List[str]] = None, p=(0.80, 0.08, 0.08, 0.04), extra_ann: bool = True):
    import wfdb
    d.mkdir(parents=True, exist_ok=True)
    morph = {"r": rng.uniform(0.8, 1.6), "qrs_w": rng.uniform(0.8, 1.3), "p": rng.uniform(0.6, 1.4),
             "t": rng.uniform(0.6, 1.4), "noise": rng.uniform(0.01, 0.03)}
    beats = _beats(duration_s, rng, p, base_rr=rng.uniform(0.65, 1.0))
    s1 = _signal(beats, fs, duration_s, rng, morph)
    s2 = 0.6 * s1 + rng.normal(0, 0.02, len(s1))
    P = np.stack([s1, s2][:len(leads)], axis=1)
    wfdb.wrsamp(name, fs=fs, units=["mV"] * P.shape[1], sig_name=leads, p_signal=P,
                fmt=["16"] * P.shape[1], comments=comments or [], write_dir=str(d))
    samples = [int(round(t * fs)) for t, _ in beats]
    symbols = [SYMS[c] for _, c in beats]
    if extra_ann and samples:                          # non-beat annotations exercise ann_index
        samples = [max(1, samples[0] - 20)] + samples
        symbols = ["+"] + symbols
    order = np.argsort(samples, kind="stable")
    samples = np.asarray(samples)[order]
    symbols = [symbols[i] for i in order]
    aux = ["(N" if s == "+" else "" for s in symbols]
    wfdb.wrann(name, "atr", samples, symbol=symbols, aux_note=aux, write_dir=str(d))
    return len(beats)


def make_databases(root: Path, seconds: float = 70.0, seed: int = 0, n_svdb: int = 5,
                   n_ptbxl: int = 12, incart_seconds: float = 45.0) -> Dict[str, str]:
    """data_root layout like the workstation: physionet/{mitdb,incartdb,svdb}, ptbxl/WFDB."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    mit = root / "physionet" / "mitdb"
    for r in sorted(set(DS1 + DS2)):
        write_record(mit, r, 360.0, seconds, np.random.default_rng(int(r)), ["MLII", "V1"])
    inc = root / "physionet" / "incartdb"
    for p, recs in INCART_OFFICIAL_PATIENT_RECORDS.items():
        prng = np.random.default_rng(1000 + p)
        for r in recs:
            write_record(inc, f"I{r:02d}", 257.0, incart_seconds, prng, ["II", "V1"],
                         comments=["<age>: 60 <sex>: M <diagnoses> synthetic", f"patient {p}", "synthetic"])
    sv = root / "physionet" / "svdb"
    for i in range(n_svdb):
        write_record(sv, f"{800 + i}", 128.0, seconds, np.random.default_rng(800 + i), ["ECG1", "ECG2"],
                     p=(0.75, 0.15, 0.07, 0.03))
    pt = root / "ptbxl" / "WFDB" / "records500" / "00000"
    rows = []
    for i in range(1, n_ptbxl + 1):
        name = f"{i:05d}_hr"
        write_record(pt, name, 500.0, 10.0, np.random.default_rng(5000 + i), ["I", "II"],
                     p=(1.0, 0.0, 0.0, 0.0), extra_ann=False)
        (pt / f"{name}.atr").unlink()                   # PTB-XL has no beat annotations
        rows.append({"ecg_id": i, "patient_id": float(100 + (i + 1) // 2),
                     "filename_hr": f"records500/00000/{name}", "filename_lr": f"records100/00000/{i:05d}_lr"})
    import pandas as pd
    pd.DataFrame(rows).to_csv(root / "ptbxl" / "ptbxl_database.csv", index=False)
    return {"mitdb": str(mit), "incart": str(inc), "svdb": str(sv), "ptbxl": str(pt)}


def make_fake_r1(r1_root: Path, fixtures: Path, data, cfg, seeds_main: int = 1, seeds_aux: int = 1,
                 seeds_cv: int = 1, seed: int = 0) -> Dict:
    """Synthetic R1 output tree: R1's real split/HP/table files (fixtures) plus SYNTHETIC
    prediction files (R1 naming and keys) and randomly initialised checkpoints. Exercises R1
    reuse code paths only."""
    import shutil
    import torch
    from .beats import Pipeline
    from .constants import ARMS, VAL5
    from .features import build_bundle
    from .training import arm_spec, build_model, r1_run_id
    r1_root = Path(r1_root)
    for sub in ("predictions", "checkpoints", "logs", "tables"):
        (r1_root / sub).mkdir(parents=True, exist_ok=True)
    for f in ("r1_hyperparameters.json", "r1_swap_split.json", "r1_aggregation_split.json"):
        shutil.copy(fixtures / f, r1_root / f.replace("r1_", "", 1))
    shutil.copy(fixtures / "r1_cv_folds.json", r1_root / "data_integrity.json")
    for f in (fixtures / "r1_tables").glob("*.csv"):
        shutil.copy(f, r1_root / "tables" / f.name)
    rng = np.random.default_rng(seed)

    def preds(db, records, sub):
        recs = data.get(db, records, Pipeline())
        b = build_bundle(recs, records, "wave", data.patient, use_subsample=sub)
        y = b.y
        pred = np.where(rng.random(len(y)) < 0.8, y, rng.integers(0, 4, len(y)))
        probs = rng.dirichlet(np.ones(4) * 0.5, len(y))
        probs[np.arange(len(y)), pred] += 2.0
        probs /= probs.sum(1, keepdims=True)
        return {"y_true": y, "y_pred": probs.argmax(1), "probs": probs.astype(np.float32),
                "mc_entropy": rng.random(len(y)).astype(np.float32),
                "mc_mi": rng.random(len(y)).astype(np.float32), "record": b.record.astype(str)}

    sw = json.loads((fixtures / "r1_swap_split.json").read_text())
    folds = json.loads((fixtures / "r1_cv_folds.json").read_text())["cv_folds"]
    n = 0
    for arm in ARMS:
        for s in range(seeds_main):
            rid = r1_run_id("E2", arm, "ds12", s)
            for ev, db, recs, sub in (("ds2", "mitdb", DS2, False),
                                      ("incart", "incart", data.records.get("incart", []), True),
                                      ("svdb", "svdb", data.records.get("svdb", []), True)):
                if recs and data.has(db):
                    np.savez_compressed(r1_root / "predictions" / f"{rid}_{ev}.npz", **preds(db, recs, sub))
                    n += 1
            a = arm_spec(arm)
            torch.save({"model_state": build_model(a, cfg).state_dict(), "epoch": 0, "score": 0.0},
                       r1_root / "checkpoints" / f"{rid}.best.pt")
            json.dump({"arm": arm, "feature_set": a["feature_set"], "synthetic": True},
                      open(r1_root / "logs" / f"{rid}_result.json", "w"))
            json.dump({"train_time_s": 12.0, "epochs_run": 10}, open(r1_root / "logs" / f"{rid}_train.json", "w"))
        for s in range(seeds_aux):
            rid = r1_run_id("E3", arm, "swap", s)
            np.savez_compressed(r1_root / "predictions" / f"{rid}_ds1.npz", **preds("mitdb", sw["test"], False))
            n += 1
        for s in range(seeds_cv):
            for f in folds:
                rid = r1_run_id("E1", arm, f"cv{f['fold']}", s)
                np.savez_compressed(r1_root / "predictions" / f"{rid}_cvtest.npz", **preds("mitdb", f["test"], False))
                n += 1
    return {"n_prediction_files": n}
