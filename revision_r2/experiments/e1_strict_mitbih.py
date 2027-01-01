"""R2-E1: strict MIT-BIH patient independence (Reviewer 1, comment 1).

Protocols reported side by side (never mixed in one comparison unless paired on the same
patients):
  R1_original           R1 models and predictions, DS-2 with 202 (201 in R1 validation)
  R1_test_only_excl202  the same R1 models evaluated on DS-2 without 202 (diagnostic only:
                        201 still shaped R1's early stopping / model selection)
  R2_strict             models retrained without 201 and 202 anywhere
Protocols: DS-1 -> DS-2 (10 seeds), swapped DS-2 -> DS-1 (5 seeds), DS-1 CV (5 folds x 3).
Paired comparisons R2_strict vs R1 use identical evaluation patients (DS-2 without 202, DS-1
without 201, CV records without 201), pairing models by seed index.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ecg_r2.bootstrap import ClassificationBootstrap, holm
from ecg_r2.constants import DS1, DS2, EXTRA_ARMS, PRIORITY_ARMS
from ecg_r2.io import atomic_write_json, write_table

from .common import (Ctx, paired_aligned, r1_runs, r2_runs, runs_rows, summarise_runs,
                     train_arm_seeds)

EVAL_NAMES = {"ds12": ["ds2_strict", "incart_all", "svdb_all"], "swap": ["ds1_strict"], "cv": ["cvtest"]}


def arms_for(ctx: Ctx) -> List[str]:
    return PRIORITY_ARMS + (EXTRA_ARMS if ctx.extended else [])


def train_all(ctx: Ctx) -> Dict[str, List[Dict]]:
    s12, sw, folds = ctx.memo["strict_ds12"], ctx.memo["strict_swap"], ctx.memo["strict_cv"]
    d = ctx.data
    ext = {}
    if d.has("incart"):
        ext["incart_all"] = ([("incart", d.records["incart"], True)], None, None)
    if d.has("svdb"):
        ext["svdb_all"] = ([("svdb", d.records["svdb"], True)], None, None)
    rec = lambda part: [r for _, r in part]  # noqa: E731
    res = {}
    res["ds12"] = train_arm_seeds(
        ctx, "E1", "strict_ds12", arms_for(ctx), ctx.seeds("main"),
        [("mitdb", rec(s12["train"]), False)], [("mitdb", rec(s12["val"]), False)],
        {"ds2_strict": ([("mitdb", rec(s12["test"]), False)], None, None), **ext})
    swap_arms = PRIORITY_ARMS + (["G_wave_pwave", "H_rr_causal_pwave"] if ctx.extended else [])
    res["swap"] = train_arm_seeds(
        ctx, "E1", "strict_swap", swap_arms, ctx.seeds("aux"),
        [("mitdb", rec(sw["train"]), False)], [("mitdb", rec(sw["val"]), False)],
        {"ds1_strict": ([("mitdb", rec(sw["test"]), False)], None, None)})
    res["cv"] = []
    for f in folds:
        res["cv"] += train_arm_seeds(
            ctx, "E1", f"strict_cv{f['fold']}", PRIORITY_ARMS, ctx.seeds("cv"),
            [("mitdb", f["train"], False)], [("mitdb", f["val"], False)],
            {"cvtest": ([("mitdb", f["test"], False)], None, None)})
    return res


def collect(ctx: Ctx, res: Dict[str, List[Dict]]) -> Dict:
    """{(protocol, eval): {arm: runs}} for R1 and strict predictions."""
    P = ctx.data.patient
    groups: Dict = {}
    folds = [f"strict_cv{f['fold']}" for f in ctx.memo["strict_cv"]]
    for arm in arms_for(ctx):
        for ev in EVAL_NAMES["ds12"]:
            groups.setdefault(("R2_strict", ev), {})[arm] = r2_runs(ctx, res["ds12"], arm, ev)
        groups.setdefault(("R2_strict", "ds1_strict"), {})[arm] = r2_runs(ctx, res["swap"], arm, "ds1_strict")
        if arm in PRIORITY_ARMS:
            groups.setdefault(("R2_strict", "cv_oof"), {})[arm] = r2_runs(ctx, res["cv"], arm, "cvtest", folds)
        # R1 (read only)
        seeds_main, seeds_aux = ctx.seeds("main"), ctx.seeds("aux")
        groups.setdefault(("R1_original", "ds2"), {})[arm] = r1_runs(ctx, "E2", arm, ["ds12"], "ds2", seeds_main, P, "mitdb")
        groups.setdefault(("R1_test_only_excl202", "ds2_strict"), {})[arm] = r1_runs(
            ctx, "E2", arm, ["ds12"], "ds2", seeds_main, P, "mitdb", exclude_records=["202"])
        for ev, db in (("incart", "incart"), ("svdb", "svdb")):
            if ctx.data.has(db):
                groups.setdefault(("R1_original", ev), {})[arm] = r1_runs(ctx, "E2", arm, ["ds12"], ev, seeds_main, P, db)
        groups.setdefault(("R1_original", "ds1_swap"), {})[arm] = r1_runs(ctx, "E3", arm, ["swap"], "ds1", seeds_aux, P, "mitdb")
        groups.setdefault(("R1_test_only_excl201", "ds1_strict"), {})[arm] = r1_runs(
            ctx, "E3", arm, ["swap"], "ds1", seeds_aux, P, "mitdb", exclude_records=["201"])
        cvs = [f"cv{i}" for i in range(5)]
        groups.setdefault(("R1_original", "cv_oof"), {})[arm] = r1_runs(ctx, "E1", arm, cvs, "cvtest", ctx.seeds("cv"), P, "mitdb", pool=True)
        groups.setdefault(("R1_test_only_excl201", "cv_oof_strict"), {})[arm] = r1_runs(
            ctx, "E1", arm, cvs, "cvtest", ctx.seeds("cv"), P, "mitdb", exclude_records=["201"], pool=True)
    return groups


def run(ctx: Ctx) -> Dict:
    res = train_all(ctx)
    ctx.memo["e1_results"] = res
    rows = []
    for k, v in res.items():
        rows += runs_rows(v, "R2-E1", f"R2_strict_{k}")
    write_table(ctx.tables("r2_mitbih_sensitivity_runs.csv"), rows)
    groups = collect(ctx, res)
    ctx.memo["e1_groups"] = groups
    summ = []
    for (proto, ev), by_arm in groups.items():
        for arm, runs in by_arm.items():
            if not runs:
                continue
            y = np.concatenate([runs[0]["y"]])
            counts = np.bincount(y, minlength=4)[:4]
            summ.append(summarise_runs(ctx, runs, ("E1", proto, ev, arm), {
                "experiment": "R2-E1", "protocol": proto, "eval": ev, "arm": arm,
                "patients_excluded": "201,202" if proto == "R2_strict" else
                ("202 (test only)" if "excl202" in proto else ("201 (test only)" if "excl201" in proto else "none")),
                "n_patients": int(len(np.unique(runs[0]["cluster"]))),
                "beats_N": int(counts[0]), "beats_S": int(counts[1]), "beats_V": int(counts[2]),
                "beats_F": int(counts[3]),
                "population": f"{proto}:{ev}"}))
    write_table(ctx.tables("r2_mitbih_sensitivity_summary.csv"), summ)
    # paired: strict retrained vs R1 on the SAME evaluation patients
    pairs = []
    pairings = [("ds2_strict", ("R2_strict", "ds2_strict"), ("R1_test_only_excl202", "ds2_strict")),
                ("ds1_strict", ("R2_strict", "ds1_strict"), ("R1_test_only_excl201", "ds1_strict")),
                ("cv_oof_strict", ("R2_strict", "cv_oof"), ("R1_test_only_excl201", "cv_oof_strict"))]
    for ev, ga, gb in pairings:
        fam = []
        for arm in PRIORITY_ARMS:
            A, B = groups.get(ga, {}).get(arm), groups.get(gb, {}).get(arm)
            if not A or not B:
                fam.append({"eval": ev, "arm": arm, "status": "missing predictions"})
                continue
            # R1 files carry no beat ids: pair at the patient level on identical records
            ra = [{k: r[k] for k in ("y", "pred", "cluster", "record")} for r in A]
            rb = [{k: r[k] for k in ("y", "pred", "cluster", "record")} for r in B]
            recs_a = set(np.concatenate([r["record"] for r in ra]).tolist())
            recs_b = set(np.concatenate([r["record"] for r in rb]).tolist())
            if recs_a != recs_b:
                fam.append({"eval": ev, "arm": arm, "status": f"different records {sorted(recs_a ^ recs_b)}"})
                continue
            clusters = np.unique(np.concatenate([r["cluster"] for r in ra]))
            cb = ClassificationBootstrap(clusters, ctx.n_boot, ctx.boot_seed("E1pair", ev, arm))
            n = min(len(ra), len(rb))
            r = cb.paired(ra[:n], rb[:n], ctx.level)
            fam.append({"experiment": "R2-E1", "eval": ev, "arm": arm, "a": "R2_strict (retrained)",
                        "b": "R1 model, same evaluation patients", "status": "ok",
                        "pairing": "patient-level, seeds matched by index", **r})
        ok = [x for x in fam if x.get("status") == "ok"]
        for x, h in zip(ok, holm([x["p_value"] for x in ok])):
            x["p_holm"] = h
            x["family"] = f"E1 strict-vs-R1 {ev}"
        pairs += fam
    write_table(ctx.tables("r2_mitbih_sensitivity_paired.csv"), pairs)
    n_runs = sum(len(v) for v in res.values())
    return {"n_runs": n_runs, "n_summary_rows": len(summ)}
