"""R2-E4: familiar-versus-unseen patient detection (Reviewer 1, comment 3).

Design (fixed in constants.py before any result):
  * Familiar patients: the first 60 % of each recording trains a dedicated model.
  * A 30 s guard interval follows; the familiar EVALUATION segment is the last 30 % of the
    same recordings (never used for training, model selection or scaling).
  * Unseen patients contribute only their last-30 % segment (same timing, same duration
    fraction, identical preprocessing); they contribute nothing to training, early stopping,
    scaling or detector fitting.
  * Each segment is cut from the raw signal BEFORE filtering and resampling, and RR history,
    context templates and neighbouring beats are built inside the segment only, so no
    zero-phase filter, window rule, template or future-context operation crosses a boundary.
  * Early stopping uses separate validation patients (their first-60 % segments).
Split A: familiar = strict DS-1 training patients, validation = strict DS-1 validation
patients, unseen = DS-2 without 202. Split B (sensitivity): the 42 strict MIT-BIH patients
shuffled with a fixed seed into 4 validation, 19 familiar and 19 unseen patients.
Residual confounding (rhythm content, recording session, clinical composition, time within
the recording) is documented in r2_limitations.md; results are not identity detection.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ecg_r2.bootstrap import AurocDesign, holm
from ecg_r2.constants import (DETECTORS, DS1, DS2, E4_EVAL_FRACTION, E4_GUARD_S, E4_SPLIT_B_SEED,
                              E4_TRAIN_FRACTION, STRICT_EXCLUDED_RECORDS, VAL5)
from ecg_r2.detectors import Scorer
from ecg_r2.io import atomic_savez, write_table
from ecg_r2.training import arm_spec, load_model, prepare

from .common import Ctx, bundle_of, runs_rows, train_arm_seeds

ARMS4 = ["A_wave", "C_rr_causal"]


class DesignInfeasible(RuntimeError):
    pass


def splits() -> Dict[str, Dict[str, List[str]]]:
    ex = set(STRICT_EXCLUDED_RECORDS)
    a = {"familiar": sorted(set(DS1) - set(VAL5) - ex), "val": [r for r in VAL5 if r not in ex],
         "unseen": [r for r in DS2 if r not in ex]}
    pool = sorted((set(DS1) | set(DS2)) - ex)
    perm = np.random.default_rng(E4_SPLIT_B_SEED).permutation(pool).tolist()
    b = {"val": sorted(perm[:4]), "familiar": sorted(perm[4:23]), "unseen": sorted(perm[23:])}
    return {"A": a, "B": b}


def segments(ctx: Ctx, records: List[str], guard: float):
    tr, ev = {}, {}
    for r in records:
        T = ctx.data.length_s("mitdb", r)
        t_end, e_start = E4_TRAIN_FRACTION * T, T - E4_EVAL_FRACTION * T
        if e_start - t_end < guard:
            raise DesignInfeasible(f"record {r}: {T:.0f} s too short for a {guard:.0f} s guard")
        tr[r], ev[r] = (0.0, round(t_end, 3)), (round(e_start, 3), round(T, 3))
    return tr, ev


def run(ctx: Ctx) -> Dict:
    guard = float(ctx.settings.extra.get("e4_guard_s", E4_GUARD_S))
    all_rows, summ, pairs, design_rows = [], [], [], []
    for sname, sp in splits().items():
        recs = sp["familiar"] + sp["val"] + sp["unseen"]
        seg_tr, seg_ev = segments(ctx, recs, guard)
        for k in ("familiar", "val", "unseen"):
            design_rows.append({"split": sname, "role": k, "records": ";".join(sp[k]),
                                "n_patients": len(sp[k]), "guard_s": guard})
        evals = {f"familiar_eval_{sname}": ([("mitdb", sp["familiar"], False)], None, seg_ev),
                 f"unseen_eval_{sname}": ([("mitdb", sp["unseen"], False)], None, seg_ev)}
        res = train_arm_seeds(ctx, "E4", f"e4_split{sname}", ARMS4, ctx.seeds("aux"),
                              [("mitdb", sp["familiar"], False)], [("mitdb", sp["val"], False)],
                              evals, segments=seg_tr, extra={"e4_split": sname, "guard_s": guard})
        all_rows += runs_rows(res, "R2-E4", f"split_{sname}")
        scores: Dict[str, List[Dict]] = {a: [] for a in ARMS4}
        for r in res:
            arm = arm_spec(r["arm"])
            tr = bundle_of(ctx, [("mitdb", sp["familiar"], False)], arm["feature_set"], arm["pipe"], seg_tr)
            fam = bundle_of(ctx, [("mitdb", sp["familiar"], False)], arm["feature_set"], arm["pipe"], seg_ev)
            uns = bundle_of(ctx, [("mitdb", sp["unseen"], False)], arm["feature_set"], arm["pipe"], seg_ev)
            overlap = set(tr.beat_id.tolist()) & set(fam.beat_id.tolist())
            if overlap:
                raise DesignInfeasible(f"training and familiar-evaluation segments share beats: {sorted(overlap)[:3]}")
            if set(uns.patient.tolist()) & set(tr.patient.tolist()):
                raise DesignInfeasible("unseen patients appear in training")
            n_wave = arm["n_ch"] * int(ctx.cfg.representation.input_length)
            trs, _, ev, _ = prepare(arm, tr, tr, {"f": fam, "u": uns}, r["seed"], n_wave)
            model = load_model(ctx.out, r["run_id"], arm, ctx.cfg, ctx.device)
            sc = Scorer(model, trs.X, trs.y, ctx.device, int(ctx.cfg.uncertainty.mc_samples))
            sf, su = sc.scores(ev["f"].X), sc.scores(ev["u"].X)
            atomic_savez(ctx.path("scores", f"e4_{r['run_id']}_split{sname}.npz"),
                         **{f"fam_{k}": v for k, v in sf.items() if not k.startswith("_")},
                         **{f"uns_{k}": v for k, v in su.items() if not k.startswith("_")},
                         fam_beat_id=fam.beat_id, uns_beat_id=uns.beat_id, fam_patient=fam.patient,
                         uns_patient=uns.patient, fam_y=fam.y, uns_y=uns.y)
            scores[r["arm"]].append({"sf": sf, "su": su, "fam": fam, "uns": uns, "seed": r["seed"]})
        for analysis in ("unmatched", "normal_beats_only"):
            for arm, lst in scores.items():
                if not lst:
                    continue
                fam, uns = lst[0]["fam"], lst[0]["uns"]
                mf = np.ones(len(fam), bool) if analysis == "unmatched" else fam.y == 0
                mu = np.ones(len(uns), bool) if analysis == "unmatched" else uns.y == 0
                des = AurocDesign(fam.patient[mf], uns.patient[mu], joint=False, n_boot=ctx.n_boot,
                                  seed=ctx.boot_seed("E4", sname, analysis), n_seeds=len(lst))
                comp = {c: int(np.sum(fam.y[mf] == i)) for i, c in enumerate("NSVF")}
                compu = {c: int(np.sum(uns.y[mu] == i)) for i, c in enumerate("NSVF")}
                for det in DETECTORS:
                    o = des.mean_over_seeds([x["sf"][det][mf] for x in lst], [x["su"][det][mu] for x in lst], ctx.level)
                    o.pop("_reps")
                    summ.append({"experiment": "R2-E4", "split": sname, "analysis": analysis,
                                 "arm": arm, "detector": det, "category": "familiar_vs_unseen_patient",
                                 "familiar_class_counts": comp, "unseen_class_counts": compu, **o})
                fam_d = []
                for det in DETECTORS:
                    if det == "msp":
                        continue
                    p = des.paired_difference([x["sf"][det][mf] for x in lst], [x["su"][det][mu] for x in lst],
                                              [x["sf"]["msp"][mf] for x in lst], [x["su"]["msp"][mu] for x in lst],
                                              ctx.level)
                    fam_d.append({"experiment": "R2-E4", "split": sname, "analysis": analysis, "arm": arm,
                                  "a": det, "b": "msp", **p})
                for x, h in zip(fam_d, holm([x["p_value"] for x in fam_d])):
                    x["p_holm"], x["family"] = h, f"E4 {sname} {analysis} {arm} detectors vs MSP"
                pairs += fam_d
            # arms compared on the same beats, per detector
            if scores["A_wave"] and scores["C_rr_causal"]:
                A, Cc = scores["A_wave"], scores["C_rr_causal"]
                if np.array_equal(A[0]["fam"].beat_id, Cc[0]["fam"].beat_id) and \
                        np.array_equal(A[0]["uns"].beat_id, Cc[0]["uns"].beat_id):
                    fam, uns = A[0]["fam"], A[0]["uns"]
                    mf = np.ones(len(fam), bool) if analysis == "unmatched" else fam.y == 0
                    mu = np.ones(len(uns), bool) if analysis == "unmatched" else uns.y == 0
                    n = min(len(A), len(Cc))
                    des = AurocDesign(fam.patient[mf], uns.patient[mu], False, ctx.n_boot,
                                      ctx.boot_seed("E4arms", sname, analysis), n_seeds=n)
                    fam_d = []
                    for det in DETECTORS:
                        p = des.paired_difference([x["sf"][det][mf] for x in A[:n]], [x["su"][det][mu] for x in A[:n]],
                                                  [x["sf"][det][mf] for x in Cc[:n]], [x["su"][det][mu] for x in Cc[:n]],
                                                  ctx.level)
                        fam_d.append({"experiment": "R2-E4", "split": sname, "analysis": analysis,
                                      "a": f"A_wave:{det}", "b": f"C_rr_causal:{det}", **p})
                    for x, h in zip(fam_d, holm([x["p_value"] for x in fam_d])):
                        x["p_holm"], x["family"] = h, f"E4 {sname} {analysis} arms"
                    pairs += fam_d
    write_table(ctx.tables("r2_patient_shift_runs.csv"), all_rows + design_rows)
    write_table(ctx.tables("r2_patient_shift_summary.csv"), summ)
    write_table(ctx.tables("r2_patient_shift_paired.csv"), pairs)
    return {"n_rows": len(summ)}
