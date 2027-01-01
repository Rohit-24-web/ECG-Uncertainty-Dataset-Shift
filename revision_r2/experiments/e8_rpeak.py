"""R2-E8: R-peak consistency (Reviewer 1, comment 6; replaces R1 E4 / Table 12).

1. Whole-record detection coverage per record and database with one-to-one matching
   (kept separate from matched-beat classification): r2_peak_matching_audit.csv (records),
   r2_peak_matching_coverage.csv (databases, class-specific matching rates, R1-rule reuse).
2. Matched-beat classification on ONE common set of target beats per database: the
   intersection of beat ids available under annotated peaks and under detected peaks; true
   labels are verified identical before any comparison. Three conditions per arm and seed:
     AA annotation-trained, annotation-tested (E1 strict models)
     AD annotation-trained, detector-tested (inputs: detector timing incl. unmatched peaks)
     DD detector-trained, detector-tested (dedicated strict models)
   This is matched-beat classification, NOT end-to-end performance.
3. Shift detection with detected peaks on BOTH sides (DD models): r2_detector_shift_summary.csv
   (DS-2 vs INCART, SVDB and PTB-XL; PTB-XL without any beat labels).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np
import pandas as pd

from ecg_r2.beats import Pipeline
from ecg_r2.bootstrap import AurocDesign, ClassificationBootstrap, align_runs, holm
from ecg_r2.constants import DETECTORS
from ecg_r2.detectors import Scorer
from ecg_r2.io import write_table
from ecg_r2.training import arm_spec, load_model, load_predictions, prepare

from .common import Ctx, bundle_of, e1_results, r2_runs, summarise_runs, train_arm_seeds

ARMS8 = ["A_wave", "C_rr_causal", "E_ctx_causal"]
DETPIPE = {"peaks": "detector"}


def coverage(ctx: Ctx) -> Dict:
    per_rec, per_db = [], []
    det = Pipeline(peaks="detector")
    for db in ("mitdb", "incart", "svdb"):
        if not ctx.data.has(db):
            continue
        recs = ctx.data.get(db, ctx.data.records[db], det)
        tot: Dict[str, float] = {}
        for r, rec in recs.items():
            m = dict(rec.matching)
            per_rec.append({"database": db, "record": r, "patient": ctx.data.patient(db, r), **m})
            for k, v in m.items():
                if isinstance(v, (int, float)) and (k.startswith("n_") or k in (
                        "annotated", "detected", "matched", "unmatched_annotations",
                        "unmatched_detections", "annotations_with_multiple_detections",
                        "detections_with_multiple_annotations", "r1_rule_reused_annotations",
                        "matched_with_usable_frame")):
                    tot[k] = tot.get(k, 0) + v
        if not tot:
            continue
        row = {"database": db, "n_records": len(recs), **tot,
               "sensitivity": tot["matched"] / tot["annotated"] if tot.get("annotated") else None,
               "ppv": tot["matched"] / tot["detected"] if tot.get("detected") else None}
        errs = [x["abs_timing_error_ms_median"] for x in per_rec if x["database"] == db
                and np.isfinite(x.get("abs_timing_error_ms_median", np.nan))]
        row["median_of_record_median_abs_error_ms"] = float(np.median(errs)) if errs else None
        for c in range(5):
            if tot.get(f"n_annotated_c{c}"):
                row[f"matching_rate_c{c}"] = tot[f"n_matched_c{c}"] / tot[f"n_annotated_c{c}"]
        per_db.append(row)
    if ctx.data.has("ptbxl"):
        _, st = ctx.data.ptbxl_bundle("wave", det)
        per_db.append({"database": "ptbxl", "note": "no beat annotations: detection coverage only",
                       **{k: v for k, v in st.items()}})
    write_table(ctx.tables("r2_peak_matching_audit.csv"), per_rec)
    write_table(ctx.tables("r2_peak_matching_coverage.csv"), per_db)
    return {"n_records": len(per_rec)}


def run(ctx: Ctx) -> Dict:
    out = coverage(ctx)
    s12 = ctx.memo["strict_ds12"]
    rec = lambda p: [r for _, r in p]  # noqa: E731
    d = ctx.data
    sets = {"ds2_strict": ("mitdb", rec(s12["test"]), False)}
    if d.has("incart"):
        sets["incart_all"] = ("incart", d.records["incart"], True)
    if d.has("svdb"):
        sets["svdb_all"] = ("svdb", d.records["svdb"], True)
    det_evals = {f"{k}_det": ([v], Pipeline(peaks="detector"), None) for k, v in sets.items()}
    # detector-trained, strict split
    dd = train_arm_seeds(ctx, "E8", "strict_ds12_detector", ARMS8, ctx.seeds("aux"),
                         [("mitdb", rec(s12["train"]), False)], [("mitdb", rec(s12["val"]), False)],
                         det_evals, pipe_override=DETPIPE)
    # annotation-trained (E1 strict models) on detector inputs
    aa = [r for r in e1_results(ctx).get("ds12", [])
          if r["arm"] in ARMS8 and r["seed"] in ctx.seeds("aux")]
    from ecg_r2.training import train_eval
    from .common import describe
    ad = []
    for a in ARMS8:
        arm = arm_spec(a)
        tr = bundle_of(ctx, [("mitdb", rec(s12["train"]), False)], arm["feature_set"], arm["pipe"])
        va = bundle_of(ctx, [("mitdb", rec(s12["val"]), False)], arm["feature_set"], arm["pipe"])
        evs = {k: bundle_of(ctx, parts, arm["feature_set"], replace(arm["pipe"], peaks="detector"))
               for k, (parts, _, _) in det_evals.items()}
        for r in aa:
            if r["arm"] != a:
                continue
            # same fingerprint as the E1 run: trains nothing, only adds detector-input evals
            res = train_eval(ctx.out, arm, tr, va, evs, r["seed"], ctx.cfg, ctx.device,
                             describe([("mitdb", rec(s12["train"]), False)]),
                             describe([("mitdb", rec(s12["val"]), False)]), ["E8"],
                             split_name="strict_ds12", stop_check=ctx.stop_requested)
            if res["run_id"] != r["run_id"]:
                raise AssertionError("E8 annotation-trained run does not match the E1 run")
            ad.append(res)
    manifest, cls_rows, pair_rows = [], [], []
    for k, (db, recs, sub) in sets.items():
        for a in ARMS8:
            runs_aa = r2_runs(ctx, aa, a, k)
            runs_ad = r2_runs(ctx, ad, a, f"{k}_det")
            runs_dd = r2_runs(ctx, dd, a, f"{k}_det")
            if not (runs_aa and runs_ad and runs_dd):
                cls_rows.append({"eval": k, "arm": a, "status": "missing predictions"})
                continue
            common = np.array(sorted(set(runs_aa[0]["beat_id"].tolist()) & set(runs_ad[0]["beat_id"].tolist())
                                     & set(runs_dd[0]["beat_id"].tolist())))
            if a == ARMS8[0]:
                ids_a, ids_d = set(runs_aa[0]["beat_id"].tolist()), set(runs_ad[0]["beat_id"].tolist())
                lab = dict(zip(runs_aa[0]["beat_id"].tolist(), runs_aa[0]["y"].tolist()))
                lab.update(dict(zip(runs_ad[0]["beat_id"].tolist(), runs_ad[0]["y"].tolist())))
                pat = dict(zip(runs_aa[0]["beat_id"].tolist(), runs_aa[0]["patient"].tolist()))
                pat.update(dict(zip(runs_ad[0]["beat_id"].tolist(), runs_ad[0]["patient"].tolist())))
                cs = set(common.tolist())
                for b in sorted(ids_a | ids_d):
                    manifest.append({"eval": k, "beat_id": b, "database": b.split("|")[0],
                                     "record": b.split("|")[1], "patient": pat[b], "label": lab[b],
                                     "in_annotation_set": b in ids_a, "in_detector_set": b in ids_d,
                                     "in_common": b in cs})
            conds = {}
            for cname, runs in (("AA", runs_aa), ("AD", runs_ad), ("DD", runs_dd)):
                sub_runs = []
                for r in runs:
                    m = np.isin(r["beat_id"], common)
                    sub_runs.append({kk: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v)
                                     for kk, v in r.items()})
                conds[cname] = align_runs(sub_runs, common)
            for c2 in ("AD", "DD"):
                if not np.array_equal(conds[c2][0]["y"], conds["AA"][0]["y"]):
                    raise AssertionError(f"{k}/{a}: labels differ between AA and {c2} on common beats")
            for cname, runs in conds.items():
                cls_rows.append(summarise_runs(ctx, runs, ("E8", k, a, cname), {
                    "experiment": "R2-E8", "eval": k, "arm": a, "condition": cname,
                    "n_common_beats": int(len(common)),
                    "n_annotation_beats": int(len(runs_aa[0]["y"])),
                    "n_detector_beats": int(len(runs_ad[0]["y"])),
                    "scope": "matched-beat classification (not end-to-end)"}))
            fam = []
            cb = ClassificationBootstrap(np.unique(conds["AA"][0]["cluster"]), ctx.n_boot,
                                         ctx.boot_seed("E8p", k, a))
            for x, y_ in (("AD", "AA"), ("DD", "AA"), ("DD", "AD")):
                n = min(len(conds[x]), len(conds[y_]))
                fam.append({"experiment": "R2-E8", "eval": k, "arm": a, "a": x, "b": y_,
                            **cb.paired(conds[x][:n], conds[y_][:n], ctx.level)})
            for x, h in zip(fam, holm([f["p_value"] for f in fam])):
                x["p_holm"], x["family"] = h, f"E8 {k} {a}"
            pair_rows += fam
    write_table(ctx.tables("r2_common_beat_manifest.csv.gz"), manifest)
    write_table(ctx.tables("r2_matched_classification.csv"), cls_rows + pair_rows)
    # shift detection with detected peaks on both sides (DD models)
    shift = []
    det_pipe = Pipeline(peaks="detector")
    for a in ("A_wave", "C_rr_causal"):
        runs = [r for r in dd if r["arm"] == a]
        if not runs:
            continue
        arm = dict(arm_spec(a), pipe=det_pipe, pipeline=det_pipe.describe())
        n_wave = arm["n_ch"] * int(ctx.cfg.representation.input_length)
        tr = bundle_of(ctx, [("mitdb", rec(s12["train"]), False)], arm["feature_set"], det_pipe)
        sides = {"ref": bundle_of(ctx, [("mitdb", rec(s12["test"]), False)], arm["feature_set"], det_pipe)}
        for db in ("incart", "svdb"):
            if d.has(db):
                sides[db] = d.bundle(db, d.records[db], arm["feature_set"], det_pipe)
        if a == "A_wave" and d.has("ptbxl"):
            pb, _ = d.ptbxl_bundle(arm["feature_set"], det_pipe)
            if len(pb):
                sides["ptbxl"] = pb
        per = []
        for r in runs:
            trs, _, ev, _ = prepare(arm, tr, tr, sides, r["seed"], n_wave)
            model = load_model(ctx.out, r["run_id"], arm, ctx.cfg, ctx.device)
            sc = Scorer(model, trs.X, trs.y, ctx.device, int(ctx.cfg.uncertainty.mc_samples))
            per.append({k: sc.scores(b.X) for k, b in ev.items()})
        for db in [k for k in sides if k != "ref"]:
            des = AurocDesign(sides["ref"].patient, sides[db].patient, False, ctx.n_boot,
                              ctx.boot_seed("E8s", a, db), n_seeds=len(per))
            for det in DETECTORS:
                o = des.mean_over_seeds([p["ref"][det] for p in per], [p[db][det] for p in per], ctx.level)
                o.pop("_reps")
                shift.append({"experiment": "R2-E8", "category": "cross_database",
                              "comparison": f"DS-2 vs {db.upper()} (detected peaks on both sides)",
                              "model_set": "R2_strict_detector_trained", "arm": a, "detector": det,
                              "grouping_unit": d.reg.grouping_unit(db), **o})
    write_table(ctx.tables("r2_detector_shift_summary.csv"), shift)
    out.update({"n_matched_rows": len(cls_rows), "n_shift_rows": len(shift)})
    return out
