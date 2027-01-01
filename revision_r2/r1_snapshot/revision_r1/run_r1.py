"""Revision round 1 - every experiment, in order, resumable.

    python -m revision_r1.run_r1            (normally started by start_revision_r1.sh)

Environment:
  ECG_PROJECT_DIR      project folder (contains src/, experiments/, configs/)
  ECG_DATA_ROOT        data folder (raw MIT-BIH / INCART / SVDB under it, e.g. data/physionet)
  ECG_OUTPUT_ROOT      EXISTING outputs - read only
  R1_ROOT              new outputs (default <ECG_OUTPUT_ROOT>/revision_r1)
  R1_HOURS             stop starting new runs after this many hours (default 72)
  R1_ONLY              optional comma list of sections to run, e.g. "E1,E2"
  R1_SEEDS_MAIN / R1_SEEDS_CV / R1_SEEDS_AUX   seeds (default 10 / 3 / 5)

Sections (each records COMPLETE / PARTIAL / FAILED / SKIPPED in status.json; a failure
never stops the others):
  P   freeze the pre-registered protocol (refuses to run if it was changed later)
  D   data: raw MIT-BIH, INCART, SVDB under several pipelines; split integrity checks
  E1  DS-1 record-level 5-fold cross-validation - all arms (R1.1, R1.9) + model selection
  E2  DS-1 -> DS-2, 10 seeds, + INCART / SVDB (R1.1, R1.3, minor: P wave)
  E3  swapped protocol DS-2 -> DS-1 (R1.1)
  E4  one R-peak detector for every database (R1.4)
  E5  dataset aggregation DS-1 + INCART (R2.4, Labdi et al.)
  E6  harmonised preprocessing ablation and shift ladder (R1.2, R1.8)
  E7  five-seed comparisons of the manuscript extended to ten seeds (R1.5)
  E8  record-level bootstrap CIs for the manuscript's DS-2 results (R1.5)
  E9  provenance of the DS-2 analysis vs. the context-model design (R1.1)
  R   reproducibility export and REVIEW_EVIDENCE.md (R1.7)
"""
from __future__ import annotations

import copy
import hashlib
import zlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import VERSION
from .beats import Pipeline, load_records
from .features import FEATURE_SETS, LATENCY, N_RR, Standardiser, build_split, shuffle_rr
from .stats import holm, paired_record_bootstrap, record_bootstrap
from .train import run_id, train_eval

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
PROJECT = Path(os.environ.get("ECG_PROJECT_DIR", Path(__file__).resolve().parents[1]))
DATA_ROOT = Path(os.environ.get("ECG_DATA_ROOT", PROJECT.parents[1] / "data"))
OLD_ROOT = Path(os.environ.get("ECG_OUTPUT_ROOT", PROJECT.parents[1] / "outputs"))
R1 = Path(os.environ.get("R1_ROOT", OLD_ROOT / "revision_r1"))
HOURS = float(os.environ.get("R1_HOURS", 72))
DEADLINE = time.time() + HOURS * 3600
ONLY = {s.strip() for s in os.environ.get("R1_ONLY", "").split(",") if s.strip()}
SEEDS_MAIN = list(range(int(os.environ.get("R1_SEEDS_MAIN", 10))))
SEEDS_CV = list(range(int(os.environ.get("R1_SEEDS_CV", 3))))
SEEDS_AUX = list(range(int(os.environ.get("R1_SEEDS_AUX", 5))))
N_BOOT = int(os.environ.get("R1_NBOOT", 2000))
N_BOOT_DET = int(os.environ.get("R1_NBOOT_DET", 1000))
EXT_CAP = 1500          # beats per external record, as in the manuscript

# DS-1 validation records used in the manuscript (Section 3.3)
VAL5 = ["114", "115", "122", "201", "207"]

ARMS = {
    "A_wave":               ("wave", Pipeline()),
    "B_rr8":                ("rr8", Pipeline()),
    "C_rr_causal":          ("rr_causal", Pipeline()),
    "D_ctx_full_rr8":       ("ctx_full", Pipeline()),
    "E_ctx_causal":         ("ctx_causal", Pipeline()),
    "F_rr_causal_shuffled": ("rr_causal_shuffled", Pipeline()),
    "G_wave_pwave":         ("wave", Pipeline(window="centered")),
    "H_rr_causal_pwave":    ("rr_causal", Pipeline(window="centered")),
}
SELECTION_CANDIDATES = ["B_rr8", "C_rr_causal", "D_ctx_full_rr8", "E_ctx_causal",
                        "G_wave_pwave", "H_rr_causal_pwave"]
CAUSAL_CANDIDATES = ["C_rr_causal", "E_ctx_causal", "G_wave_pwave", "H_rr_causal_pwave"]
COMPARISONS = [   # (a, b, question) - one Holm family per protocol
    ("C_rr_causal", "A_wave", "causal RR vs waveform only"),
    ("B_rr8", "C_rr_causal", "non-causal vs causal RR"),
    ("C_rr_causal", "F_rr_causal_shuffled", "RR timing vs shuffled RR"),
    ("E_ctx_causal", "C_rr_causal", "causal context vs causal RR"),
    ("D_ctx_full_rr8", "B_rr8", "full (non-causal) context vs non-causal RR"),
    ("D_ctx_full_rr8", "E_ctx_causal", "non-causal vs causal context"),
    ("G_wave_pwave", "A_wave", "P-wave window vs R-start window"),
    ("H_rr_causal_pwave", "C_rr_causal", "P-wave window + causal RR vs causal RR"),
]


def arm_spec(name: str) -> Dict:
    fs, pipe = ARMS[name]
    chans, rr_kind, causal = FEATURE_SETS[fs]
    return {"name": name, "feature_set": fs, "pipeline": pipe.describe(), "pipe": pipe,
            "n_ch": len(chans), "n_rr": N_RR[rr_kind], "causal": causal,
            "latency": LATENCY[fs]}


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
def _status_path():
    return R1 / "status.json"


def status() -> Dict:
    try:
        return json.loads(_status_path().read_text())
    except Exception:  # noqa: BLE001
        return {}


def set_status(name, **kw):
    st = status()
    st[name] = {**st.get(name, {}), **kw, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = _status_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, default=str))
    os.replace(tmp, _status_path())


class Partial(Exception):
    pass


def section(name: str, fn, *a, **kw):
    if ONLY and name not in ONLY:
        return None
    print(f"\n===== {name} =====", flush=True)
    set_status(name, status="RUNNING", detail="")
    t0 = time.time()
    try:
        out = fn(*a, **kw)
        set_status(name, status="COMPLETE", minutes=round((time.time() - t0) / 60, 1))
        return out
    except Partial as p:
        set_status(name, status="PARTIAL", detail=str(p), minutes=round((time.time() - t0) / 60, 1))
    except Skip as s:
        set_status(name, status="SKIPPED", detail=str(s))
    except Exception as exc:  # noqa: BLE001
        set_status(name, status="FAILED", detail=repr(exc), traceback=traceback.format_exc(),
                   minutes=round((time.time() - t0) / 60, 1))
        print(f"*** {name} FAILED: {exc!r}", flush=True)
    return None


class Skip(Exception):
    pass


def tables(name: str) -> Path:
    p = R1 / "tables"
    p.mkdir(parents=True, exist_ok=True)
    return p / name


# --------------------------------------------------------------------------- #
# P: pre-registration
# --------------------------------------------------------------------------- #
def protocol_dict() -> Dict:
    return {"version": VERSION,
            "arms": {k: {kk: vv for kk, vv in arm_spec(k).items() if kk != "pipe"} for k in ARMS},
            "backbone": "ResNet1D (manuscript), first conv widened to the number of channels; "
                        "hyper-parameters = the DS-1-validation choice for ResNet1D (hpo_ds12_best.json)",
            "splits": {"ds12": "train DS-1 minus validation records, validate on " + ",".join(VAL5)
                       + ", test DS-2 (22 records)",
                       "cv": "DS-1 22 records in 5 record-level folds; 3 inner-validation records "
                             "drawn from the training folds",
                       "swap": "train DS-2 (5 records held out for validation), test DS-1",
                       "agg": "train DS-1 + 37 INCART records, test DS-2, 35 held-out INCART "
                              "records, SVDB",
                       "det": "ds12 with Pan-Tompkins R peaks for every database"},
            "seeds": {"main": SEEDS_MAIN, "cv": SEEDS_CV, "aux": SEEDS_AUX},
            "selection_rule": "primary model = candidate arm with the highest pooled out-of-fold "
                              "macro-F1 in DS-1 cross-validation (E1). DS-2 is never used for "
                              "a choice. Candidates: " + ", ".join(SELECTION_CANDIDATES)
                              + "; a causal-only choice among " + ", ".join(CAUSAL_CANDIDATES),
            "comparisons": [{"a": a, "b": b, "question": q} for a, b, q in COMPARISONS],
            "multiplicity": "Holm within each protocol",
            "statistical_unit": "record (patient); two-level bootstrap, 2000 resamples"}


def freeze_protocol():
    R1.mkdir(parents=True, exist_ok=True)
    p = R1 / "PROTOCOL.json"
    cur = protocol_dict()
    h = hashlib.sha256(json.dumps(cur, sort_keys=True).encode()).hexdigest()
    if p.exists():
        old = json.loads(p.read_text())
        if old["sha256"] != h:
            raise RuntimeError("PROTOCOL.json differs from this code's protocol. The protocol was "
                               "frozen before training and must not change; restore the original "
                               "code or start a new R1_ROOT deliberately.")
        print(f"protocol frozen at {old['frozen_at']} (sha256 {h[:12]}) - unchanged")
        return
    p.write_text(json.dumps({"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": h,
                             "protocol": cur}, indent=2, default=str))
    print(f"protocol frozen now (sha256 {h[:12]})")


# --------------------------------------------------------------------------- #
# D: data
# --------------------------------------------------------------------------- #
class Data:
    def __init__(self, cfg):
        self.cfg, self.fs = cfg, float(cfg.representation.sampling_rate)
        self.dirs, self.recs = {}, {}

    def locate(self):
        from src.data.annotated_sources import acquire
        for db in ("mitdb", "incart", "svdb"):
            st = acquire(db, search_root=str(DATA_ROOT), work_dir=str(DATA_ROOT / "physionet"),
                         max_records=0, allow_download=True, per_record_timeout_s=600,
                         total_timeout_s=7200, verbose=True)
            if st.usable:
                self.dirs[db] = (Path(st.directory), sorted(st.records_available))
            else:
                print(f"[{db}] not available: {st.status} {st.detail}")
        if "mitdb" not in self.dirs:
            raise RuntimeError("raw MIT-BIH not available - nothing in this revision can run")

    def get(self, db: str, pipe: Pipeline) -> Dict:
        key = (db, pipe.key())
        if key not in self.recs:
            d, recs = self.dirs[db]
            cap = None if db == "mitdb" else EXT_CAP
            self.recs[key] = load_records(d, db, recs, self.cfg, R1 / "cache" / "beats", pipe, cap)
        return self.recs[key]


def check_integrity(data: Data) -> Dict:
    from src.data.beat_annotated import DS1, DS2
    m = data.get("mitdb", Pipeline())
    missing = sorted(set(DS1 + DS2) - set(m))
    rep = {"missing_ds_records": missing}
    if missing:
        raise RuntimeError(f"DS-1/DS-2 records missing: {missing}")
    folds = cv_folds(m)
    rep["cv_folds"] = folds
    train_ds12 = set(DS1) - set(VAL5)
    assert not (train_ds12 & set(DS2)) and not (set(VAL5) & set(DS2))
    for f in folds:
        assert not (set(f["train"]) & set(f["test"])) and not (set(f["val"]) & set(f["test"]))
        assert not (set(f["train"]) & set(f["val"]))
    counts = {}
    for name, recs in (("DS1_train", sorted(train_ds12)), ("DS1_val", VAL5), ("DS2", DS2)):
        y = np.concatenate([m[r].y for r in recs])
        counts[name] = np.bincount(y[y < 4], minlength=4).tolist()
    rep["class_counts_NSVF"] = counts
    rep["manuscript_counts_NSVF"] = {"DS1_train": [36433, 697, 3337, 409],
                                     "DS1_val": [9425, 247, 451, 6], "DS2": [44245, 1837, 3221, 388]}
    rep["counts_match_manuscript"] = counts == rep["manuscript_counts_NSVF"]
    # the default pipeline must reproduce the manuscript's beats (load_annotated)
    from src.data.beat_annotated import load_annotated
    d, _ = data.dirs["mitdb"]
    ref = load_annotated(d, "mitdb", data.cfg, records=["100"])
    rep["default_pipeline_reproduces_manuscript_beats"] = bool(
        np.array_equal(ref.X, m["100"].X) and np.array_equal(ref.y, m["100"].y))
    agreement = {}
    for db in data.dirs:
        det = data.get(db, Pipeline(peaks="detector"))
        a = [r.peak_agreement for r in det.values() if r.peak_agreement]
        if a:
            agreement[db] = {"sensitivity": float(np.sum([x["matched_annotations"] for x in a])
                                                  / np.sum([x["annotated"] for x in a])),
                             "ppv": float(np.sum([x["matched_detections"] for x in a])
                                          / np.sum([x["detected"] for x in a])),
                             "records": len(a)}
    rep["r_peak_detector_vs_annotations"] = agreement
    (R1 / "data_integrity.json").write_text(json.dumps(rep, indent=2, default=str))
    if not rep["default_pipeline_reproduces_manuscript_beats"]:
        raise RuntimeError("default pipeline does not reproduce the manuscript's beats")
    print(json.dumps({k: rep[k] for k in ("class_counts_NSVF", "counts_match_manuscript",
                                          "r_peak_detector_vs_annotations")}, indent=1))
    return rep


def cv_folds(m: Dict, k: int = 5) -> List[Dict]:
    """DS-1 records dealt into k folds ordered by S+F content, so minority beats spread."""
    from src.data.beat_annotated import DS1
    load = sorted(DS1, key=lambda r: -int(((m[r].y == 1) | (m[r].y == 3)).sum()))
    folds = [load[i::k] for i in range(k)]
    out = []
    for i in range(k):
        rest = sorted(set(DS1) - set(folds[i]))
        rng = np.random.default_rng(100 + i)
        val = sorted(rng.choice(rest, 3, replace=False).tolist())
        out.append({"fold": i, "test": sorted(folds[i]), "val": val,
                    "train": sorted(set(rest) - set(val))})
    return out


def swap_split(m: Dict) -> Dict:
    from src.data.beat_annotated import DS1, DS2
    rng = np.random.default_rng(7)
    for _ in range(5000):
        val = sorted(rng.choice(DS2, 5, replace=False).tolist())
        c = sum(np.bincount(m[r].y, minlength=5) for r in val)
        tot = sum(np.bincount(m[r].y, minlength=5) for r in DS2)
        if all(c[i] >= 20 for i in (0, 1, 2)) and all(
                tot[i] == 0 or (tot[i] - c[i]) / tot[i] >= 0.6 for i in range(4)):
            break
    return {"train": sorted(set(DS2) - set(val)), "val": val, "test": list(DS1)}


# --------------------------------------------------------------------------- #
# generic runner
# --------------------------------------------------------------------------- #
def prepared(data: Data, arm: Dict, split: Dict, seed: int):
    """Build standardised (X, y, rec) for train/val and every eval set of a split."""
    fs = arm["feature_set"]
    real_fs = "rr_causal" if fs == "rr_causal_shuffled" else fs
    def part(db, recs, sub=False, pipe=None):
        recs_data = data.get(db, pipe or arm["pipe"])
        return build_split(recs_data, recs, data.fs, real_fs, use_subsample=sub)
    tr_parts = [part(db, r, sub) for db, r, sub in split["train"]]
    tr = tuple(np.concatenate([p[i] for p in tr_parts]) for i in range(3))
    va_parts = [part(db, r, sub) for db, r, sub in split["val"]]
    va = tuple(np.concatenate([p[i] for p in va_parts]) for i in range(3))
    n_wave = arm["n_ch"] * int(data.cfg.representation.input_length)
    st = Standardiser(n_wave, arm["n_rr"]).fit(tr[0])
    def fin(t, salt):
        X = st.transform(t[0])
        if fs == "rr_causal_shuffled":
            X = shuffle_rr(X, n_wave, seed * 1000 + salt)
        return (X, t[1], t[2])
    evals = {}
    for name, (db, recs, sub, pipe) in split["evals"].items():
        if db in data.dirs:
            evals[name] = fin(part(db, recs, sub, pipe), zlib.crc32(name.encode()) % 997)
    return fin(tr, 1), fin(va, 2), evals


def run_arms(experiment: str, data: Data, cfg, device, arms: List[str], seeds: List[int],
             splits: Dict[str, Dict]) -> List[Dict]:
    out, stopped = [], False
    for split_name, split in splits.items():
        for a in arms:
            arm = arm_spec(a)
            if split.get("pipe_override"):
                arm = dict(arm, pipe=split["pipe_override"](arm["pipe"]),
                           pipeline=split["pipe_override"](arm["pipe"]).describe())
            for s in seeds:
                rid = run_id(experiment, a, split_name, s)
                done = (R1 / "logs" / f"{rid}_result.json").exists()
                if not done and time.time() > DEADLINE:
                    stopped = True
                    continue
                tr, va, ev = prepared(data, arm, split, s)
                r = train_eval(R1, experiment, arm, split_name, s, cfg, device, tr, va, ev,
                               deadline=DEADLINE)
                if r is None:
                    stopped = True
                else:
                    out.append(r)
    if stopped:
        raise Partial(f"time budget reached: {len(out)} runs finished, re-run to resume")
    return out


def load_preds(rid: str, eval_name: str) -> Optional[Dict]:
    f = R1 / "predictions" / f"{rid}_{eval_name}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {"y": z["y_true"], "pred": z["y_pred"], "rec": z["record"]}


def summarise(experiment: str, arms: List[str], seeds: List[int], split_names: List[str],
              eval_name: str, label: str, pool_splits: bool = False) -> pd.DataFrame:
    """Per arm: record-bootstrap CI and seed mean/SD. With pool_splits (CV), the folds of
    one seed are concatenated first (out-of-fold predictions)."""
    rows, runs_by_arm = [], {}
    for a in arms:
        runs = []
        for s in seeds:
            parts = [load_preds(run_id(experiment, a, sp, s), eval_name) for sp in split_names]
            parts = [p for p in parts if p is not None]
            if not parts or (pool_splits and len(parts) < len(split_names)):
                continue
            if pool_splits:
                runs.append({k: np.concatenate([p[k] for p in parts]) for k in ("y", "pred", "rec")})
            else:
                runs.extend(parts)
        if not runs:
            continue
        runs_by_arm[a] = runs
        bs = record_bootstrap(runs, n_boot=N_BOOT)
        from .stats import metrics_from_confusion, per_record_confusions
        per_seed = [metrics_from_confusion(per_record_confusions(
            r["y"], r["pred"], r["rec"], sorted(set(r["rec"]))).sum(0))["macro_f1"] for r in runs]
        row = {"protocol": label, "eval": eval_name, "arm": a,
               "causal": arm_spec(a)["causal"], "latency": arm_spec(a)["latency"],
               "n_seeds": len(runs), "n_records": bs["n_records"],
               "macro_f1_seed_mean": float(np.mean(per_seed)),
               "macro_f1_seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None}
        for m in ("macro_f1", "Se_S", "PPV_S", "Se_V", "PPV_V", "Se_F", "PPV_F", "accuracy"):
            row[m] = bs[m]["point"]
            row[f"{m}_ci_low"], row[f"{m}_ci_high"] = bs[m]["ci_low"], bs[m]["ci_high"]
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(tables(f"r1_{label}_{eval_name}_summary.csv"), index=False)
    pairs = []
    for a, b, q in COMPARISONS:
        if a in runs_by_arm and b in runs_by_arm:
            r = paired_record_bootstrap(runs_by_arm[a], runs_by_arm[b], n_boot=N_BOOT)
            pairs.append({"protocol": label, "eval": eval_name, "a": a, "b": b, "question": q, **r})
    if pairs:
        adj = holm([p["p_bootstrap"] for p in pairs])
        for p, h in zip(pairs, adj):
            p["p_holm"] = h
        pd.DataFrame(pairs).to_csv(tables(f"r1_{label}_{eval_name}_paired.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# experiments
# --------------------------------------------------------------------------- #
def e1_cv(data, cfg, device):
    m = data.get("mitdb", Pipeline())
    folds = cv_folds(m)
    splits = {f"cv{f['fold']}": {"train": [("mitdb", f["train"], False)],
                                 "val": [("mitdb", f["val"], False)],
                                 "evals": {"cvtest": ("mitdb", f["test"], False, None)}}
              for f in folds}
    try:
        run_arms("E1", data, cfg, device, list(ARMS), SEEDS_CV, splits)
    finally:
        df = summarise("E1", list(ARMS), SEEDS_CV, list(splits), "cvtest", "E1_cv", pool_splits=True)
        if not df.empty:
            sel = {}
            for name, cands in (("primary", SELECTION_CANDIDATES), ("causal", CAUSAL_CANDIDATES)):
                c = df[df["arm"].isin(cands)]
                if len(c) == len(cands):
                    best = c.sort_values("macro_f1", ascending=False).iloc[0]
                    sel[name] = {"arm": best["arm"], "cv_macro_f1": float(best["macro_f1"]),
                                 "candidates": c.set_index("arm")["macro_f1"].round(4).to_dict()}
            if sel:
                p = R1 / "selection.json"
                if not p.exists():   # the first complete CV decides; it is never overwritten
                    p.write_text(json.dumps({"decided_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                             "rule": protocol_dict()["selection_rule"], **sel},
                                            indent=2))
                print("selection (DS-1 CV only):", json.loads(p.read_text()))


def _ds12_split(pipe_override=None):
    from src.data.beat_annotated import DS1, DS2
    d = {"train": [("mitdb", sorted(set(DS1) - set(VAL5)), False)],
         "val": [("mitdb", VAL5, False)],
         "evals": {"ds2": ("mitdb", list(DS2), False, None),
                   "incart": ("incart", None, True, None),
                   "svdb": ("svdb", None, True, None)}}
    if pipe_override:
        d["pipe_override"] = pipe_override
    return d


def _fill_ext(data, split):
    ev = {}
    for name, (db, recs, sub, pipe) in split["evals"].items():
        if db not in data.dirs:
            continue
        ev[name] = (db, recs if recs is not None else data.dirs[db][1], sub, pipe)
    split = dict(split, evals=ev)
    return split


def e2_ds12(data, cfg, device):
    split = _fill_ext(data, _ds12_split())
    # E4 cross-check: the same annotation-trained models on detector-peaked test sets
    for db, nm in (("mitdb", "ds2_det"), ("incart", "incart_det"), ("svdb", "svdb_det")):
        if db in data.dirs:
            base = split["evals"]["ds2" if db == "mitdb" else db]
            split["evals"][nm] = (db, base[1], base[2], "DETECTOR")
    try:
        run_arms_with_detector_evals("E2", data, cfg, device, list(ARMS), SEEDS_MAIN, {"ds12": split})
    finally:
        for ev in ("ds2", "incart", "svdb", "ds2_det", "incart_det", "svdb_det"):
            summarise("E2", list(ARMS), SEEDS_MAIN, ["ds12"], ev, "E2_ds12")


def run_arms_with_detector_evals(experiment, data, cfg, device, arms, seeds, splits):
    """Like run_arms, but eval entries whose pipeline is 'DETECTOR' use the arm's pipeline
    with Pan-Tompkins peaks (the centred-window arms keep their window)."""
    fixed = {}
    for sn, sp in splits.items():
        fixed[sn] = sp
    out, stopped = [], False
    for sn, split in fixed.items():
        for a in arms:
            arm = arm_spec(a)
            ev_split = dict(split)
            ev_split["evals"] = {k: (db, r, sub, (Pipeline(**{**arm["pipe"].__dict__, "peaks": "detector"})
                                                  if pipe == "DETECTOR" else pipe))
                                 for k, (db, r, sub, pipe) in split["evals"].items()}
            for s in seeds:
                rid = run_id(experiment, a, sn, s)
                if not (R1 / "logs" / f"{rid}_result.json").exists() and time.time() > DEADLINE:
                    stopped = True
                    continue
                tr, va, ev = prepared(data, arm, ev_split, s)
                r = train_eval(R1, experiment, arm, sn, s, cfg, device, tr, va, ev, deadline=DEADLINE)
                if r is None:
                    stopped = True
                else:
                    out.append(r)
    if stopped:
        raise Partial(f"time budget reached: {len(out)} runs finished, re-run to resume")
    return out


def e3_swap(data, cfg, device):
    m = data.get("mitdb", Pipeline())
    sw = swap_split(m)
    (R1 / "swap_split.json").write_text(json.dumps(sw, indent=2))
    splits = {"swap": {"train": [("mitdb", sw["train"], False)], "val": [("mitdb", sw["val"], False)],
                       "evals": {"ds1": ("mitdb", sw["test"], False, None)}}}
    arms = ["A_wave", "B_rr8", "C_rr_causal", "D_ctx_full_rr8", "E_ctx_causal",
            "G_wave_pwave", "H_rr_causal_pwave"]
    try:
        run_arms("E3", data, cfg, device, arms, SEEDS_AUX, splits)
    finally:
        summarise("E3", arms, SEEDS_AUX, ["swap"], "ds1", "E3_swap")


def e4_detector(data, cfg, device):
    split = _fill_ext(data, _ds12_split(pipe_override=lambda p: Pipeline(
        **{**p.__dict__, "peaks": "detector"})))
    arms = ["A_wave", "C_rr_causal", "E_ctx_causal"]
    try:
        run_arms("E4", data, cfg, device, arms, SEEDS_AUX, {"ds12det": split})
    finally:
        for ev in ("ds2", "incart", "svdb"):
            summarise("E4", arms, SEEDS_AUX, ["ds12det"], ev, "E4_detector_peaks")


def e5_aggregation(data, cfg, device):
    from src.data.beat_annotated import DS1, DS2
    if "incart" not in data.dirs:
        raise Skip("INCART not available")
    inc = list(data.dirs["incart"][1])
    perm = np.random.default_rng(11).permutation(inc).tolist()
    a_tr, a_val, b_te = sorted(perm[:37]), sorted(perm[37:40]), sorted(perm[40:])
    (R1 / "aggregation_split.json").write_text(json.dumps(
        {"incart_train": a_tr, "incart_val": a_val, "incart_test": b_te}, indent=2))
    split = {"train": [("mitdb", sorted(set(DS1) - set(VAL5)), False), ("incart", a_tr, True)],
             "val": [("mitdb", VAL5, False), ("incart", a_val, True)],
             "evals": {"ds2": ("mitdb", list(DS2), False, None),
                       "incart_heldout": ("incart", b_te, True, None)}}
    if "svdb" in data.dirs:
        split["evals"]["svdb"] = ("svdb", data.dirs["svdb"][1], True, None)
    # DS-1-only reference on exactly the same held-out INCART records
    ref = _fill_ext(data, _ds12_split())
    ref["evals"]["incart_heldout"] = ("incart", b_te, True, None)
    arms = ["C_rr_causal", "E_ctx_causal"]
    try:
        run_arms("E5", data, cfg, device, arms, SEEDS_AUX, {"agg": split, "ds1only": ref})
    finally:
        for ev in ("ds2", "incart_heldout", "svdb"):
            for sp in ("agg", "ds1only"):
                summarise("E5", arms, SEEDS_AUX, [sp], ev, f"E5_{sp}")


def e6_preprocessing(data, cfg, device):
    """Harmonised preprocessing ablation and shift ladder, DS-1-trained models."""
    import torch
    from src.data.beat_annotated import DS1, DS2
    from .shift import Scorer, detection_rows
    from .train import build
    variants = [("filter: none", Pipeline(filt="none")),
                ("filter: 1-30 Hz", Pipeline(filt="bp1-30")),
                ("resampling: linear", Pipeline(resample="linear")),
                ("normalisation: z-score", Pipeline(norm="zscore")),
                ("window: fixed 1.2 s", Pipeline(winrule="fixed")),
                ("R peaks: Pan-Tompkins", Pipeline(peaks="detector"))]
    ptb = _ptbxl_beats(cfg)
    rows = []
    f_out = tables("r1_E6_preprocessing_and_ladder_per_seed.csv")
    if f_out.exists():
        rows = pd.read_csv(f_out).to_dict("records")
    done = {(r["arm"], r["seed"], r["comparison"]) for r in rows}
    half_a, half_b = DS2[::2], DS2[1::2]
    for a in ("A_wave", "C_rr_causal"):
        arm = arm_spec(a)
        for s in SEEDS_AUX:
            rid = run_id("E2", a, "ds12", s)
            best = R1 / "checkpoints" / f"{rid}.best.pt"
            if not best.exists():
                continue
            comps = [v[0] for v in variants] + ["patients: DS-2 half B vs half A",
                                                 "database: INCART (same pipeline)",
                                                 "database: SVDB (same pipeline)",
                                                 "database: PTB-XL (Pan-Tompkins peaks)"]
            if all((a, s, c) in done for c in comps):
                continue
            if time.time() > DEADLINE:
                raise Partial("time budget reached")
            split = _fill_ext(data, _ds12_split())
            tr, va, ev = prepared(data, arm, split, s)
            model = build(arm, cfg).to(device)
            model.load_state_dict(torch.load(best, map_location=device, weights_only=False)["model_state"])
            model.eval()
            sc = Scorer(model, tr[0], tr[1], device, int(cfg.uncertainty.mc_samples))
            ref_X, ref_y, ref_r = ev["ds2"]
            ref = sc.scores(ref_X)

            def add(comp, ref_s, ref_rec, ext_s, ext_rec, n_ext):
                for d in detection_rows(ref_s, ref_rec, ext_s, ext_rec, N_BOOT_DET):
                    rows.append({"arm": a, "seed": s, "comparison": comp, "n_ext_beats": n_ext, **d})

            for name, pipe in variants:
                if (a, s, name) in done:
                    continue
                # the model and its RR standardiser stay exactly as trained (default
                # pipeline); ONLY the DS-2 test beats are re-extracted with the variant
                v_split = {"train": split["train"], "val": split["val"],
                           "evals": {"v": ("mitdb", list(DS2), False, pipe)}}
                _, _, vev = prepared(data, arm, v_split, s)
                Xv, yv, rv = vev["v"]
                add(name, ref, ref_r, sc.scores(Xv), rv, len(yv))
            # patient shift within MIT-BIH, same pipeline
            ma, mb = np.isin(ref_r, half_a), np.isin(ref_r, half_b)
            add("patients: DS-2 half B vs half A", {k: v[ma] for k, v in ref.items()}, ref_r[ma],
                {k: v[mb] for k, v in ref.items()}, ref_r[mb], int(mb.sum()))
            for db, nm in (("incart", "database: INCART (same pipeline)"),
                           ("svdb", "database: SVDB (same pipeline)")):
                if db in ev:
                    add(nm, ref, ref_r, sc.scores(ev[db][0]), ev[db][2], len(ev[db][1]))
            if ptb is not None and a == "A_wave":
                add("database: PTB-XL (Pan-Tompkins peaks)", ref, ref_r, sc.scores(ptb[0]), ptb[1],
                    len(ptb[0]))
            pd.DataFrame(rows).to_csv(f_out, index=False)
            print(f"  E6 {a} seed {s}: {len(rows)} rows")
    df = pd.DataFrame(rows)
    if not df.empty:
        summ = df.groupby(["arm", "comparison", "detector"])[["auroc", "ci_low", "ci_high"]].mean()
        summ = summ.join(df.groupby(["arm", "comparison", "detector"])["auroc"].std().rename("auroc_seed_sd"))
        summ.round(4).reset_index().to_csv(tables("r1_E6_preprocessing_and_ladder_summary.csv"), index=False)


def _ptbxl_beats(cfg):
    try:
        disc = json.loads((OLD_ROOT / "results" / "logs" / "dataset_discovery.json").read_text())
        if not disc.get("ptbxl_available"):
            return None
        from src.data.ptbxl import load_ptbxl_ood
        o = load_ptbxl_ood(disc["ptbxl_paths"], disc["ptbxl"], cfg, seed=cfg.experiment.seeds[0])
        return o.X, np.asarray(o.record_ids).astype(str)
    except Exception as exc:  # noqa: BLE001
        print("PTB-XL not loaded for the ladder:", repr(exc))
        return None


def e7_ten_seeds(cfg5, device):
    """Extend the manuscript's five-seed arms to ten seeds with the project's own training
    code (experiments.round2). New runs are written to R1/e7; the original five seeds are
    read from the existing outputs."""
    from experiments import round2 as R2
    from experiments.run_experiment import BudgetExceeded
    from src.data.mitbih import load_mitbih
    from src.utils import ResultsIO
    disc_f = OLD_ROOT / "results" / "logs" / "dataset_discovery.json"
    if not disc_f.exists() or not (OLD_ROOT / "results" / "logs" / "hpo_ds12_best.json").exists():
        raise Skip("earlier outputs (dataset_discovery.json / hpo_*_best.json) not found")
    io_old, io_new = ResultsIO(OLD_ROOT), ResultsIO(R1 / "e7")
    disc = json.loads(disc_f.read_text())
    p = disc["mitbih_paths"]
    data = load_mitbih(p["train_csv"], p["test_csv"], val_fraction=cfg5.data.val_fraction,
                       seed=cfg5.experiment.seeds[0], expected_length=cfg5.representation.input_length)
    new_seeds = [s for s in range(10) if s >= 5]
    best_i, best_d = R2.load_best_hp(io_old, "intra"), R2.load_best_hp(io_old, "ds12")
    arms = []
    for m, b in best_i.items():
        if not b["is_default"]:
            arms.append(dict(model=m, cfg=R2.apply_hp(cfg5, b["hp"]), seeds=new_seeds,
                             tag=f"tuned_{R2.hp_key(b['hp'])}", label=f"{m}-tuned", table="e7_intra_runs"))
    try:
        rows_i = R2.run_protocol(arms, data, io_new, device, deadline=DEADLINE)
    except BudgetExceeded as exc:
        raise Partial(f"time budget reached in E7: {exc}")
    ds, _ = R2.prepare_ds12(cfg5, io_new, DATA_ROOT, DATA_ROOT / "physionet", allow_download=True)
    cfg_ds = R2.ds12_cfg(cfg5)
    arms_d = []
    for m in ("PlainCNN1D", "ECGNet", "BiLSTM", "Acharya2017"):
        if m in best_d:
            hp = best_d[m]["hp"]
            arms_d.append(dict(model=m, cfg=R2.apply_hp(cfg_ds, hp), seeds=new_seeds,
                               tag=f"ds12_{R2.hp_key(hp)}", label=f"{m}-DS12", table="e7_ds12_runs"))
    try:
        rows_d = R2.run_protocol(arms_d, ds, io_new, device, deadline=DEADLINE)
    except BudgetExceeded as exc:
        raise Partial(f"time budget reached in E7: {exc}")
    # combine with the original seeds 0-4 and test again on ten seeds
    out = []
    for fname, new_rows, pairs in (
            ("round2_intra_runs.csv", rows_i,
             [(f"{m}-tuned", m) for m in best_i] +
             [("ECGNet-tuned", f"{m}-tuned") for m in best_i if m != "ECGNet"]),
            ("round2_ds12_runs.csv", rows_d,
             [("ECGNet-DS12", f"{m}-DS12") for m in ("PlainCNN1D", "BiLSTM", "ResNet1D",
                                                     "Kachuee2018", "Acharya2017")])):
        olds = [fname] + (["round3_ds12_wave_runs.csv"] if "ds12" in fname else [])
        frames = []
        for of in olds:
            f_ = OLD_ROOT / "results" / "tables" / of
            if f_.exists():
                d_ = pd.read_csv(f_)
                if {"label", "seed", "macro_f1"} <= set(d_.columns):
                    frames.append(d_[["label", "seed", "macro_f1"]])
        old_rows = pd.concat(frames) if frames else pd.DataFrame(columns=["label", "seed", "macro_f1"])
        if fname.startswith("round2_intra"):
            main = pd.read_csv(OLD_ROOT / "results" / "tables" / "revision_train_val_test_runs.csv") \
                if (OLD_ROOT / "results" / "tables" / "revision_train_val_test_runs.csv").exists() else None
            if main is not None:
                old_rows = pd.concat([old_rows, main.rename(columns={"model": "label",
                                     "test_macro_f1": "macro_f1"})[["label", "seed", "macro_f1"]]])
        new = pd.DataFrame(new_rows)[["label", "seed", "macro_f1"]] if new_rows else pd.DataFrame(
            columns=["label", "seed", "macro_f1"])
        allr = pd.concat([old_rows, new]).drop_duplicates(["label", "seed"])
        allr.to_csv(tables(f"r1_E7_{fname.replace('round2_', '').replace('.csv', '')}_10seeds.csv"),
                    index=False)
        from src.statistics.tests import paired_comparison
        res = []
        for a, b in pairs:
            A = allr[allr.label == a].set_index("seed")["macro_f1"]
            B = allr[allr.label == b].set_index("seed")["macro_f1"]
            sh = sorted(set(A.index) & set(B.index))
            if len(sh) < 2:
                continue
            c = paired_comparison(A.loc[sh].values, B.loc[sh].values, a, b, seed=0)
            res.append({"a": a, "b": b, "n_seeds": len(sh), "mean_difference": c["mean_difference"],
                        "ci95_low": c["ci95_low"], "ci95_high": c["ci95_high"], "p": c["preferred_p"],
                        "test": c.get("preferred_test")})
        if res:
            adj = holm([r["p"] for r in res])
            for r, h in zip(res, adj):
                r["p_holm"] = h
            pd.DataFrame(res).to_csv(tables(f"r1_E7_{fname.replace('round2_', '').replace('_runs.csv', '')}"
                                            f"_paired_10seeds.csv"), index=False)
        out += res
    return out


def e8_existing_bootstrap(data):
    """Record-level CIs for every DS-2 result already in the manuscript."""
    from src.data.beat_annotated import DS2
    m = data.get("mitdb", Pipeline())
    rec = np.concatenate([np.full(int((m[r].y < 4).sum()), r) for r in DS2])
    y_ref = np.concatenate([m[r].y[m[r].y < 4] for r in DS2])
    runs_by_label, report = {}, {}
    for f in sorted((OLD_ROOT / "results" / "tables").glob("*.csv")):
        try:
            df = pd.read_csv(f)
        except Exception:  # noqa: BLE001
            continue
        if not {"label", "seed", "experiment_id"} <= set(df.columns):
            continue
        for _, r in df.iterrows():
            lab = str(r["label"])
            if "DS12" not in lab and "ds12" not in lab:
                continue
            p = OLD_ROOT / "results" / "predictions" / f"{r['experiment_id']}_test.npz"
            if not p.exists():
                continue
            z = np.load(p)
            if len(z["y_true"]) != len(y_ref) or not np.array_equal(z["y_true"], y_ref):
                report.setdefault("order_mismatch", []).append(r["experiment_id"])
                continue
            runs_by_label.setdefault(lab, {})[int(r["seed"])] = {"y": z["y_true"], "pred": z["y_pred"],
                                                                 "rec": rec}
    rows = []
    for lab, d in sorted(runs_by_label.items()):
        bs = record_bootstrap(list(d.values()), n_boot=N_BOOT)
        row = {"label": lab, "n_seeds": len(d), "n_records": bs["n_records"]}
        for k in ("macro_f1", "Se_S", "PPV_S", "Se_V", "PPV_V", "Se_F", "PPV_F"):
            row[k], row[f"{k}_ci_low"], row[f"{k}_ci_high"] = (bs[k]["point"], bs[k]["ci_low"],
                                                               bs[k]["ci_high"])
        rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(tables("r1_E8_manuscript_ds2_record_bootstrap.csv"), index=False)
    pairs, labs = [], set(runs_by_label)
    base = [l for l in ("ResNet1D+RR-DS12", "ResNet1D-DS12") if l in labs]
    for b in base:
        for a in sorted(labs - {b}):
            r = paired_record_bootstrap(list(runs_by_label[a].values()), list(runs_by_label[b].values()),
                                        n_boot=N_BOOT)
            pairs.append({"a": a, "b": b, **r})
    if pairs:
        adj = holm([p["p_bootstrap"] for p in pairs])
        for p, h in zip(pairs, adj):
            p["p_holm"] = h
        pd.DataFrame(pairs).to_csv(tables("r1_E8_manuscript_ds2_paired_record_bootstrap.csv"), index=False)
    report["labels"] = {k: len(v) for k, v in runs_by_label.items()}
    (R1 / "e8_report.json").write_text(json.dumps(report, indent=2))
    if not rows:
        raise Skip("no DS-2 prediction files of the earlier runs were found")


def e9_provenance():
    """When did the DS-2 per-record analysis and the context-model runs happen?"""
    root = OLD_ROOT / "results"
    def times(patterns):
        out = []
        for pat in patterns:
            out += [(p.stat().st_mtime, str(p.relative_to(OLD_ROOT))) for p in root.rglob(pat)]
        return sorted(out)
    per_record = times(["*per_record*", "*error_contribution*", "*false_s*", "*record_exclusion*"])
    context = times(["*ctx*_train.json", "*context*_train.json", "*nbr*_train.json", "*tmpl*_train.json",
                     "*ctx*runs*.csv", "*context*runs*.csv"])
    fmt = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))  # noqa: E731
    rep = {"note": "File modification times on the workstation. They show the ORDER of events "
                   "only; the manuscript text must state which DS-2 observation motivated the "
                   "context model. This revision adds DS-2-independent evidence instead (E1, E3, E5).",
           "first_per_record_analysis_file": [fmt(per_record[0][0]), per_record[0][1]] if per_record else None,
           "first_context_model_file": [fmt(context[0][0]), context[0][1]] if context else None,
           "n_per_record_files": len(per_record), "n_context_files": len(context)}
    if per_record and context:
        rep["context_after_per_record_analysis"] = bool(context[0][0] > per_record[0][0])
    (R1 / "provenance_ds2_vs_context.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=1))


# --------------------------------------------------------------------------- #
def main():
    sys.path.insert(0, str(PROJECT))
    os.chdir(PROJECT)
    from src.utils import get_device, load_config
    R1.mkdir(parents=True, exist_ok=True)
    print(f"revision {VERSION}\n project {PROJECT}\n data {DATA_ROOT}\n read-only outputs {OLD_ROOT}"
          f"\n new outputs {R1}\n budget {HOURS} h", flush=True)
    cfg5 = load_config(PROJECT / "configs" / "config.yaml")
    cfg5.paths.output_root = str(OLD_ROOT)
    cfg = copy.deepcopy(cfg5)
    cfg.data.num_classes, cfg.data.class_names = 4, ["N", "S", "V", "F"]
    hp_f = OLD_ROOT / "results" / "logs" / "hpo_ds12_best.json"
    hp = json.loads(hp_f.read_text()).get("ResNet1D", {}).get("hp") if hp_f.exists() else None
    if hp:
        cfg.training.learning_rate, cfg.training.weight_decay = float(hp["learning_rate"]), float(hp["weight_decay"])
        cfg.training.batch_size, cfg.training.class_weight_power = int(hp["batch_size"]), float(hp["class_weight_power"])
        cfg.model.dropout = float(hp["dropout"])
    if os.environ.get("R1_EPOCHS"):          # tests only: short training
        cfg.training.epochs = cfg5.training.epochs = int(os.environ["R1_EPOCHS"])
        cfg.training.patience = cfg5.training.patience = 99
    (R1 / "hyperparameters.json").write_text(json.dumps(
        {"source": str(hp_f) if hp else "config defaults (hpo_ds12_best.json not found)",
         "learning_rate": cfg.training.learning_rate, "weight_decay": cfg.training.weight_decay,
         "batch_size": cfg.training.batch_size, "class_weight_power": cfg.training.class_weight_power,
         "dropout": cfg.model.dropout, "epochs_max": cfg.training.epochs,
         "early_stopping_patience": cfg.training.patience, "optimizer": "AdamW, cosine schedule",
         "mc_samples": cfg.uncertainty.mc_samples, "channels": list(cfg.model.channels)}, indent=2))
    device = get_device()

    section("P", freeze_protocol)
    if status().get("P", {}).get("status") == "FAILED":
        print("protocol check failed - stopping")
        return
    data = Data(cfg)
    ok = section("D", lambda: (data.locate(), check_integrity(data))[1])
    if ok is None and (not ONLY or "D" in ONLY):
        print("data check failed - stopping before any training")
        return
    if ONLY and "D" not in ONLY:
        data.locate()
    section("E1", e1_cv, data, cfg, device)
    section("E2", e2_ds12, data, cfg, device)
    section("E3", e3_swap, data, cfg, device)
    section("E4", e4_detector, data, cfg, device)
    section("E5", e5_aggregation, data, cfg, device)
    section("E6", e6_preprocessing, data, cfg, device)
    section("E7", e7_ten_seeds, cfg5, device)
    section("E8", e8_existing_bootstrap, data)
    section("E9", e9_provenance)
    from .evidence import write_evidence, export_release
    section("R", lambda: (export_release(PROJECT, OLD_ROOT, R1), write_evidence(R1, OLD_ROOT)))
    st = status()
    bad = [k for k, v in st.items() if v.get("status") in ("FAILED", "PARTIAL", "RUNNING")]
    (R1 / "RUN_STATUS").write_text(("DONE_WITH_GAPS " + " ".join(bad)) if bad else "DONE")
    print("\nfinished:", "DONE" if not bad else f"DONE_WITH_GAPS ({', '.join(bad)})")


if __name__ == "__main__":
    main()
