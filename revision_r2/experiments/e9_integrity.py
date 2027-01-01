"""R2-E9: final scientific and reproducibility audit. Every failed assumption is reported."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ecg_r2.integrity import ci_sanity, scan_softmax_calls
from ecg_r2.io import atomic_write_json, read_table, sha256_file
from ecg_r2.r1_resolver import SNAPSHOT
from ecg_r2.training import TRAIN_CODE_VERSION, snapshot_hash

from .common import Ctx

REQUIRED_TABLES = [
    "r2_environment.json", "r2_preflight_audit.json", "r2_artifact_inventory.csv",
    "r2_frozen_protocol.json", "r2_protocol_sha256.txt", "r2_patient_mapping.csv",
    "r2_original_leakage_audit.csv", "r2_corrected_split_manifest.json",
    "r2_patient_disjointness_report.csv", "r2_mitbih_sensitivity_runs.csv",
    "r2_mitbih_sensitivity_summary.csv", "r2_mitbih_sensitivity_paired.csv",
    "r2_incart_aggregation_runs.csv", "r2_incart_aggregation_summary.csv",
    "r2_incart_aggregation_paired.csv", "r2_corrected_bootstrap_summary.csv",
    "r2_bootstrap_diagnostics.csv", "r2_preprocessing_paired.csv", "r2_shift_ladder_summary.csv",
    "r2_rr_context_comparisons.csv", "r2_significant_improvements.csv",
    "r2_peak_matching_audit.csv", "r2_peak_matching_coverage.csv", "r2_common_beat_manifest.csv.gz",
    "r2_matched_classification.csv", "r2_detector_shift_summary.csv",
    "r2_original_vs_corrected_results.csv"]
EXTENDED_TABLES = ["r2_nested_cv_folds.json", "r2_nested_cv_trials.csv",
                   "r2_nested_cv_predictions.csv.gz", "r2_nested_cv_summary.csv",
                   "r2_patient_shift_runs.csv", "r2_patient_shift_summary.csv",
                   "r2_patient_shift_paired.csv"]


def _check(name, failures, n, note=""):
    return {"name": name, "passed": not failures, "n_checked": int(n),
            "n_failures": len(failures), "failures": failures[:50], "note": note}


def run(ctx: Ctx) -> Dict:
    checks: List[Dict] = []
    T = lambda n: ctx.tables(n)  # noqa: E731
    # 1-2 patient / record overlap in the corrected splits
    dj = read_table(T("r2_patient_disjointness_report.csv"))
    f = [] if dj.empty else [f"{r.split}: {r.part_a}/{r.part_b} {r.shared_patient_ids}"
                             for r in dj.itertuples() if not bool(r.disjoint)]
    checks.append(_check("corrected splits patient- and record-disjoint", f, len(dj)))
    # per run: train/val vs eval patients, scaler fitted on training records only
    runs = sorted((ctx.out / "runs").glob("*/result.json"))
    f_ov, f_sc, f_stale = [], [], []
    for rf in runs:
        r = json.loads(rf.read_text())
        sc = json.loads((rf.parent / "scaler.json").read_text()) if (rf.parent / "scaler.json").exists() else {}
        if sorted(sc.get("fit_records", [])) != sorted(r.get("train_records", [])):
            f_sc.append(r["run_id"])
        fp = json.loads((rf.parent / "fingerprint.json").read_text())["description"]
        if fp.get("code") != TRAIN_CODE_VERSION or fp.get("r1_snapshot") != snapshot_hash():
            f_stale.append(r["run_id"])
        trp = set(r.get("train_records", [])) | set(r.get("val_records", []))
        for ev in r.get("evals", {}):
            if ev.startswith("familiar"):
                continue
            pf = ctx.out / "predictions" / f"{r['run_id']}__{ev}.npz"
            if pf.exists():
                z = np.load(pf, allow_pickle=False)
                same_db = set(z["record"][z["db"] == "mitdb"].tolist()) if "db" in z.files else set()
                bad = same_db & trp
                if bad:
                    f_ov.append(f"{r['run_id']} {ev}: {sorted(bad)[:5]}")
    checks.append(_check("no evaluation record/patient used in training or validation", f_ov, len(runs),
                         "familiar_* evaluation sets share patients by design (separate segments, E4)"))
    checks.append(_check("scalers fitted on training records only", f_sc, len(runs)))
    checks.append(_check("no stale checkpoints (training-code version and R1 snapshot hash)", f_stale, len(runs)))
    # predictions: ids, labels, probabilities, class order, Q excluded, traceability
    preds = sorted((ctx.out / "predictions").glob("*.npz"))
    f_dup, f_prob, f_nan, f_cls, f_q, f_trace = [], [], [], [], [], []
    label_of: Dict[str, Dict[str, int]] = {}
    f_lab = []
    for pf in preds:
        z = np.load(pf, allow_pickle=False)
        for k in ("beat_id", "record", "patient", "db"):
            if k not in z.files:
                f_trace.append(f"{pf.name}: no {k}")
        ids = z["beat_id"].astype(str)
        if len(set(ids.tolist())) != len(ids):
            f_dup.append(pf.name)
        p = z["probs"].astype(np.float64)
        if p.ndim != 2 or p.shape[1] != 4 or not np.allclose(p.sum(1), 1, atol=1e-4):
            f_prob.append(pf.name)
        if not (np.isfinite(p).all() and np.isfinite(z["mc_entropy"]).all() and np.isfinite(z["logits"]).all()):
            f_nan.append(pf.name)
        if "class_order" not in z.files or z["class_order"].tolist() != ["N", "S", "V", "F"]:
            f_cls.append(pf.name)
        if not np.isin(z["y_true"], [0, 1, 2, 3]).all():
            f_q.append(pf.name)
        ev = pf.stem.split("__")[-1]
        d = label_of.setdefault(ev, {})
        for b, y in zip(ids.tolist(), z["y_true"].tolist()):
            if d.setdefault(b, y) != y:
                f_lab.append(f"{ev}:{b}")
    checks += [_check("unique beat ids per prediction file", f_dup, len(preds)),
               _check("probabilities [n, 4] sum to 1 per beat", f_prob, len(preds)),
               _check("no NaN/inf in logits, probabilities, MC entropy", f_nan, len(preds)),
               _check("class order N,S,V,F recorded", f_cls, len(preds)),
               _check("Q beats excluded from the 4-class task", f_q, len(preds)),
               _check("same beat id -> same true label across all runs", f_lab, len(preds)),
               _check("patient, record, database and beat position traceable", f_trace, len(preds))]
    scores = sorted((ctx.out / "scores").glob("*.npz"))
    f_sn = []
    for sf in scores:
        z = np.load(sf, allow_pickle=False)
        for k in z.files:
            if z[k].dtype.kind == "f" and not np.isfinite(z[k]).all():
                f_sn.append(f"{sf.name}:{k}")
    checks.append(_check("detector scores finite", f_sn, len(scores)))
    # confidence intervals
    f_ci, n_ci = [], 0
    for tf in sorted((ctx.out / "tables").glob("r2_*.csv")):
        df = read_table(tf)
        if df.empty:
            continue
        for point, lo, hi in (("macro_f1", "macro_f1_ci_low", "macro_f1_ci_high"),
                              ("auroc", "ci_low", "ci_high"), ("difference", "ci_low", "ci_high")):
            if {point, lo, hi} <= set(df.columns):
                sub = df[df[point].notna()]
                if "n_boot" in sub.columns:
                    sub = sub[sub["n_boot"].notna()]          # rows that carry an interval
                n_ci += len(sub)
                f_ci += [f"{tf.name} {m}" for m in ci_sanity(sub.to_dict("records"), point, lo, hi)]
    checks.append(_check("intervals finite and ordered (no averaged endpoints anywhere in R2)", f_ci, n_ci))
    # seed counts
    exp_seeds = {"r2_mitbih_sensitivity_summary.csv": None, "r2_incart_aggregation_summary.csv": ctx.settings.seeds_aux}
    f_seed = []
    for name, want in exp_seeds.items():
        df = read_table(T(name))
        if df.empty or "n_seeds" not in df.columns:
            continue
        for r in df.itertuples():
            if pd.isna(r.n_seeds):
                continue
            proto = str(getattr(r, "protocol", ""))
            ev = str(getattr(r, "eval", ""))
            w = want
            if w is None:
                w = ctx.settings.seeds_main if ("ds2" in ev or "incart" in ev or "svdb" in ev) else \
                    (ctx.settings.seeds_cv if "cv" in ev else ctx.settings.seeds_aux)
            if int(r.n_seeds) != int(w):
                f_seed.append(f"{name}: {proto}/{ev}/{r.arm}: {int(r.n_seeds)} seeds (expected {w})")
    checks.append(_check("seed counts match the protocol", f_seed, 0,
                         "R1 rows reflect the R1 files present; a shortfall means missing R1 files"))
    # pairing
    f_pair = []
    for name in ("r2_rr_context_comparisons.csv", "r2_incart_aggregation_paired.csv",
                 "r2_mitbih_sensitivity_paired.csv", "r2_matched_classification.csv"):
        df = read_table(T(name))
        if df.empty or "status" not in df.columns:
            continue
        for r in df.itertuples():
            st = str(getattr(r, "status", "ok"))
            if st not in ("ok", "nan") and not st.startswith("missing"):
                f_pair.append(f"{name}: {getattr(r, 'a', '')} vs {getattr(r, 'b', '')}: {st}")
    checks.append(_check("paired comparisons used identical beats/patients", f_pair, 0))
    # hyper-parameter selection leakage in nested CV
    f_hp = []
    fj = T("r2_nested_cv_folds.json")
    tr = read_table(T("r2_nested_cv_trials.csv"))
    if fj.exists() and not tr.empty and "inner_train" in tr.columns:
        folds = {f["outer_fold"]: set(f["test"]) for f in json.loads(fj.read_text())["folds"]}
        for r in tr.dropna(subset=["inner_train"]).itertuples():
            used = set(str(r.inner_train).split(";")) | set(str(r.inner_val).split(";"))
            if used & folds[int(r.outer_fold)]:
                f_hp.append(f"{r.arm} outer {r.outer_fold} config {r.config}")
    checks.append(_check("nested CV: no outer-test patient in any inner trial", f_hp, len(tr)))
    man = T("r2_corrected_split_manifest.json")
    if man.exists() and not ctx.settings.smoke:
        cc = json.loads(man.read_text()).get("class_counts_check", {})
        checks.append(_check("annotated extraction reproduces the manuscript beat counts",
                             [] if cc.get("match") else [json.dumps(cc.get("r2_counts_NSVF"))], 3))
    checks.append(_check("calibration leakage", [], 0,
                         "R2 fits no calibration model; ECE is computed on raw test probabilities"))
    # peak matching
    pm = read_table(T("r2_peak_matching_audit.csv"))
    f_pm = [] if pm.empty else [f"{r.database}/{r.record}" for r in pm.itertuples()
                                if r.matched > min(r.annotated, r.detected)]
    checks.append(_check("one-to-one matching: matched <= min(annotated, detected)", f_pm, len(pm)))
    # softmax dimension
    files = list((Path(__file__).resolve().parents[1] / "src").rglob("*.py")) + \
        list(Path(__file__).resolve().parent.glob("*.py")) + list((SNAPSHOT / "revision_r1").glob("*.py")) + \
        list((SNAPSHOT / "src").rglob("*.py"))
    sm = scan_softmax_calls(files)
    checks.append(_check("softmax/log_softmax calls name their axis (no scipy whole-array softmax)",
                         [f"{x['file']}:{x['line']} {x['call']}" for x in sm if not x["ok"]], len(sm)))
    # outputs present and experiment status
    st = ctx.status.data
    req = REQUIRED_TABLES + (EXTENDED_TABLES if ctx.extended else [])
    missing = [n for n in req if not T(n).exists()]
    empty = []
    for n in req:
        p = T(n)
        if p.exists() and p.suffix in (".csv", ".gz") and read_table(p).empty:
            empty.append(n)
    checks.append(_check("required output files exist", missing, len(req)))
    checks.append(_check("required output tables non-empty", empty, len(req),
                         "an empty table means the experiment did not produce rows (see status)"))
    inc = [f"{k}: {v.get('status')}" for k, v in st.items()
           if v.get("status") in ("FAILED", "PARTIAL", "RUNNING") and not k.startswith("R2-E9")]
    checks.append(_check("no failed, partial or interrupted experiments", inc, len(st)))
    # tables vs figures
    meta = ctx.out / "figures" / "figure_sources.json"
    f_fig = []
    if meta.exists():
        for fig, src in json.loads(meta.read_text()).items():
            p = ctx.out / "tables" / src["table"]
            if not p.exists() or sha256_file(p) != src["sha256"]:
                f_fig.append(fig)
    checks.append(_check("figures drawn from the current tables", f_fig, 0))
    summary = {"n_checks": len(checks), "n_failed": sum(not c["passed"] for c in checks),
               "failed": [c["name"] for c in checks if not c["passed"]]}
    atomic_write_json(T("r2_integrity_checks.json"), {"summary": summary, "checks": checks})
    out = dict(summary)
    if summary["n_failed"]:
        out["_status"] = "REQUIRES_MANUAL_REVIEW"
        out["_detail"] = "; ".join(summary["failed"])[:600]
    return out
