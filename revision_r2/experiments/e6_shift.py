"""R2-E6: corrected shift ladder (Reviewer 1, comments 4 and 5; replaces R1 E6 / Table 15).

Four categories, never merged and never subtracted from one another:
  preprocessing_sensitivity      DS-2 beats under the default pipeline vs the same recordings
                                 under one changed step (R1's six variants). Common target
                                 beats only; the SAME patients are resampled jointly on both
                                 sides; beat availability is reported separately.
  heldout_cohort_heterogeneity   DS-2 half A vs half B (different held-out patients; formerly
                                 mislabelled as a patient shift). Independent resampling.
  cross_database                 DS-2 vs INCART / SVDB (annotated peaks, same pipeline), and
                                 the all-detector common pipeline including PTB-XL (in
                                 r2_detector_shift_summary.csv from E8). Independent resampling.
  familiar_vs_unseen_patient     taken from R2-E4 (dedicated models).
Model sets: R1_original (R1 E2 checkpoints A_wave / C_rr_causal, seeds 0-4, read only;
reference DS-2 with 202) and R2_strict (E1 strict models; reference DS-2 without 202).
Intervals: patient-cluster bootstrap of the seed-mean AUROC (no endpoint averaging).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np

from ecg_r2.beats import Pipeline
from ecg_r2.bootstrap import AurocDesign, ClassificationBootstrap, holm
from ecg_r2.constants import DETECTORS, DS1, DS2, PREPROCESSING_VARIANTS, VAL5
from ecg_r2.detectors import Scorer
from ecg_r2.features import Bundle
from ecg_r2.io import atomic_savez, read_table, write_table
from ecg_r2.training import (FingerprintMismatch, arm_spec, load_model, prepare, predict,
                             reuse_r1_model)

from .common import Ctx, bundle_of, e1_results

ARMS6 = ["A_wave", "C_rr_causal"]


def _models(ctx: Ctx, arm_name: str):
    """[(model_set, seed, model, train_parts, ref_records)]"""
    arm = arm_spec(arm_name)
    out = []
    train = sorted(set(DS1) - set(VAL5))
    for s in ctx.seeds("aux"):
        try:
            m, rid = reuse_r1_model(ctx.r1_root(), "E2", arm, "ds12", s, ctx.cfg, ctx.device)
            out.append(("R1_original", s, m, rid, train, list(DS2)))
        except (FileNotFoundError, FingerprintMismatch) as exc:
            ctx.memo.setdefault("e6_missing", []).append(f"R1 {arm_name} s{s}: {exc}")
    s12 = ctx.memo.get("strict_ds12")
    for r in e1_results(ctx).get("ds12", []):
        if r["arm"] == arm_name and r["seed"] in ctx.seeds("aux"):
            m = load_model(ctx.out, r["run_id"], arm, ctx.cfg, ctx.device)
            out.append(("R2_strict", r["seed"], m, r["run_id"], [x for _, x in s12["train"]],
                        [x for _, x in s12["test"]]))
    return arm, out


def run(ctx: Ctx) -> Dict:
    ladder, prep_rows, cls_rows = [], [], []
    for arm_name in ARMS6:
        arm, models = _models(ctx, arm_name)
        n_wave = arm["n_ch"] * int(ctx.cfg.representation.input_length)
        for mset in ("R1_original", "R2_strict"):
            ms = [m for m in models if m[0] == mset]
            if not ms:
                continue
            train_recs, ref_recs = ms[0][4], ms[0][5]
            tr = bundle_of(ctx, [("mitdb", train_recs, False)], arm["feature_set"], arm["pipe"])
            ref = bundle_of(ctx, [("mitdb", ref_recs, False)], arm["feature_set"], arm["pipe"])
            sides = {"ref": ref}
            for name, over in PREPROCESSING_VARIANTS:
                sides[name] = bundle_of(ctx, [("mitdb", ref_recs, False)], arm["feature_set"],
                                        replace(arm["pipe"], **over))
            for db in ("incart", "svdb"):
                if ctx.data.has(db):
                    sides[f"db:{db}"] = ctx.data.bundle(db, ctx.data.records[db], arm["feature_set"], arm["pipe"])
            if arm_name == "A_wave" and ctx.data.has("ptbxl"):
                det_pipe = replace(arm["pipe"], peaks="detector")
                sides["ref_detector"] = bundle_of(ctx, [("mitdb", ref_recs, False)], arm["feature_set"], det_pipe)
                pb, pstats = ctx.data.ptbxl_bundle(arm["feature_set"], det_pipe)
                if len(pb):
                    sides["db:ptbxl"] = pb
                ctx.memo["ptbxl_stats"] = pstats
            per_seed = []
            for (_, seed, model, rid, _, _) in ms:
                trs, _, ev, _ = prepare(arm, tr, tr, sides, seed, n_wave)
                sc = Scorer(model, trs.X, trs.y, ctx.device, int(ctx.cfg.uncertainty.mc_samples))
                S = {k: sc.scores(b.X) for k, b in ev.items()}
                P = {k: S[k].pop("_probs").argmax(1) for k in S}
                atomic_savez(ctx.path("scores", f"e6_{mset}_{rid}.npz"),
                             **{f"{k}__{d}": v for k, s in S.items() for d, v in s.items()},
                             **{f"{k}__beat_id": ev[k].beat_id for k in ev})
                per_seed.append({"S": S, "P": P, "seed": seed})
            # ---- preprocessing sensitivity: common beats, joint resampling
            for name, _ in PREPROCESSING_VARIANTS:
                a, b = sides["ref"], sides[name]
                common = np.intersect1d(a.beat_id, b.beat_id)
                ia = np.flatnonzero(np.isin(a.beat_id, common))
                ib = np.flatnonzero(np.isin(b.beat_id, common))
                ia = ia[np.argsort(a.beat_id[ia])]
                ib = ib[np.argsort(b.beat_id[ib])]
                if not np.array_equal(a.beat_id[ia], b.beat_id[ib]) or not np.array_equal(a.y[ia], b.y[ib]):
                    raise AssertionError(f"{name}: common beats or labels do not align")
                des = AurocDesign(a.patient[ia], b.patient[ib], joint=True, n_boot=ctx.n_boot,
                                  seed=ctx.boot_seed("E6", mset, arm_name, name), n_seeds=len(per_seed))
                for det in DETECTORS:
                    o = des.mean_over_seeds([x["S"]["ref"][det][ia] for x in per_seed],
                                            [x["S"][name][det][ib] for x in per_seed], ctx.level)
                    o.pop("_reps")
                    ladder.append({"experiment": "R2-E6", "category": "preprocessing_sensitivity",
                                   "comparison": f"default vs {name}", "r1_comparison": name,
                                   "model_set": mset, "arm": arm_name, "detector": det,
                                   "grouping_unit": "patient", **o})
                # classification on the same beats, default vs variant inputs (paired)
                cb = ClassificationBootstrap(a.patient[ia], ctx.n_boot, ctx.boot_seed("E6c", mset, arm_name, name))
                ra = [{"y": a.y[ia], "pred": x["P"]["ref"][ia], "cluster": a.patient[ia]} for x in per_seed]
                rb = [{"y": b.y[ib], "pred": x["P"][name][ib], "cluster": b.patient[ib]} for x in per_seed]
                pr = cb.paired(rb, ra, ctx.level)
                cls_rows.append({"experiment": "R2-E6", "model_set": mset, "arm": arm_name,
                                 "variant": name, "measure": "macro-F1 variant minus default (common beats)", **pr})
                ra_n = {r: int(np.sum(a.record == r)) for r in ref_recs}
                rb_n = {r: int(np.sum(b.record == r)) for r in ref_recs}
                prep_rows.append({"experiment": "R2-E6", "model_set": mset, "arm": arm_name, "variant": name,
                                  "n_beats_default": int(len(a)), "n_beats_variant": int(len(b)),
                                  "n_common_beats": int(len(common)),
                                  "n_only_default": int(len(a) - len(common)),
                                  "n_only_variant": int(len(b) - len(common)),
                                  "records_with_fewer_variant_beats": int(sum(rb_n[r] < ra_n[r] for r in ref_recs)),
                                  "n_patients": int(len(np.unique(a.patient)))})
            # ---- held-out cohort heterogeneity: DS-2 halves (independent)
            half_a = [r for r in DS2[::2] if r in ref_recs]
            half_b = [r for r in DS2[1::2] if r in ref_recs]
            ma, mb = np.isin(ref.record, half_a), np.isin(ref.record, half_b)
            des = AurocDesign(ref.patient[ma], ref.patient[mb], joint=False, n_boot=ctx.n_boot,
                              seed=ctx.boot_seed("E6h", mset, arm_name), n_seeds=len(per_seed))
            for det in DETECTORS:
                o = des.mean_over_seeds([x["S"]["ref"][det][ma] for x in per_seed],
                                        [x["S"]["ref"][det][mb] for x in per_seed], ctx.level)
                o.pop("_reps")
                ladder.append({"experiment": "R2-E6", "category": "heldout_cohort_heterogeneity",
                               "comparison": "DS-2 half A vs half B (different held-out patients)",
                               "r1_comparison": "patients: DS-2 half B vs half A",
                               "model_set": mset, "arm": arm_name, "detector": det,
                               "grouping_unit": "patient", **o})
            # ---- cross-database, annotated peaks, same pipeline (independent)
            for db, label in (("incart", "database: INCART (same pipeline)"),
                              ("svdb", "database: SVDB (same pipeline)")):
                key = f"db:{db}"
                if key not in sides:
                    continue
                b = sides[key]
                des = AurocDesign(ref.patient, b.patient, joint=False, n_boot=ctx.n_boot,
                                  seed=ctx.boot_seed("E6d", mset, arm_name, db), n_seeds=len(per_seed))
                for det in DETECTORS:
                    o = des.mean_over_seeds([x["S"]["ref"][det] for x in per_seed],
                                            [x["S"][key][det] for x in per_seed], ctx.level)
                    o.pop("_reps")
                    ladder.append({"experiment": "R2-E6", "category": "cross_database",
                                   "comparison": f"DS-2 vs {db.upper()} (annotated peaks, same pipeline)",
                                   "r1_comparison": label, "model_set": mset, "arm": arm_name,
                                   "detector": det, "grouping_unit": ctx.data.reg.grouping_unit(db), **o})
            if "db:ptbxl" in sides:
                a, b = sides["ref_detector"], sides["db:ptbxl"]
                des = AurocDesign(a.patient, b.patient, joint=False, n_boot=ctx.n_boot,
                                  seed=ctx.boot_seed("E6p", mset, arm_name), n_seeds=len(per_seed))
                for det in DETECTORS:
                    o = des.mean_over_seeds([x["S"]["ref_detector"][det] for x in per_seed],
                                            [x["S"]["db:ptbxl"][det] for x in per_seed], ctx.level)
                    o.pop("_reps")
                    ladder.append({"experiment": "R2-E6", "category": "cross_database",
                                   "comparison": "DS-2 vs PTB-XL (detected peaks on BOTH sides, common pipeline)",
                                   "r1_comparison": "database: PTB-XL (Pan-Tompkins peaks)",
                                   "model_set": mset, "arm": arm_name, "detector": det,
                                   "grouping_unit": ctx.data.reg.grouping_unit("ptbxl"),
                                   "note": "annotation-trained model; R1 used annotated peaks for DS-2 "
                                           "and detected peaks for PTB-XL", **o})
    write_table(ctx.tables("r2_shift_ladder_summary.csv"), ladder)
    write_table(ctx.tables("r2_preprocessing_paired.csv"), prep_rows + cls_rows)
    merge_e4(ctx)
    out = {"n_ladder_rows": len(ladder)}
    if ctx.memo.get("e6_missing"):
        out["_status"] = "PARTIAL" if ladder else "FAILED"
        out["_detail"] = "; ".join(ctx.memo["e6_missing"])[:600]
    return out


def merge_e4(ctx: Ctx) -> int:
    """(Re)insert the familiar-vs-unseen rows of R2-E4 into the ladder table (idempotent)."""
    import pandas as pd
    lad = read_table(ctx.tables("r2_shift_ladder_summary.csv"))
    if not lad.empty and "category" in lad.columns:
        lad = lad[lad["category"] != "familiar_vs_unseen_patient"]
    e4 = read_table(ctx.tables("r2_patient_shift_summary.csv"))
    if e4.empty:
        if not lad.empty:
            write_table(ctx.tables("r2_shift_ladder_summary.csv"), lad)
        return 0
    e4 = e4.copy()
    e4["experiment"] = "R2-E4 (via E6)"
    e4["category"] = "familiar_vs_unseen_patient"
    e4["comparison"] = ("familiar vs unseen patients, split " + e4["split"].astype(str) + ", "
                        + e4["analysis"].astype(str))
    e4["model_set"] = "R2_dedicated_E4"
    out = pd.concat([lad, e4], ignore_index=True) if not lad.empty else e4
    write_table(ctx.tables("r2_shift_ladder_summary.csv"), out)
    return int(len(e4))
