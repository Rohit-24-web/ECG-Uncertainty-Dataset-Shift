"""R2-E3: nested patient-grouped cross-validation on strict DS-1 (Reviewer 1, comment 2).

5 outer x 3 inner patient-disjoint folds over DS-1 without 201. For every arm and outer fold,
each configuration of the pre-specified search space (constants.NESTED_SEARCH_SPACE, fixed
without reference to DS-2) is trained on two inner folds and scored on the third (validation
macro-F1, which also drives early stopping); the configuration with the best mean inner score
is refitted on the outer training records (3 of them held for early stopping) with the CV
seeds and evaluated once on the outer test fold. Scaling is fitted on each training set only.

The context models were motivated by an earlier DS-2 error analysis; nested CV does not undo
that history, so every result here is labelled EXPLORATORY.
"""
from __future__ import annotations

import gzip
from typing import Dict, List

import numpy as np

from ecg_r2.config import with_hparams
from ecg_r2.constants import E7_COMPARISONS, NESTED_SEARCH_SPACE, PRIORITY_ARMS
from ecg_r2.io import atomic_write_json, write_table

from .common import Ctx, paired_rows, r2_runs, summarise_runs, train_arm_seeds


def run(ctx: Ctx) -> Dict:
    folds = ctx.memo["nested"]
    space = NESTED_SEARCH_SPACE[: ctx.settings.nested_configs] if ctx.settings.nested_configs \
        else NESTED_SEARCH_SPACE
    recs_all = ctx.data.get("mitdb", sorted({r for f in folds for r in f["test"]}))
    fold_info = []
    for f in folds:
        def cc(rs):
            y = np.concatenate([recs_all[r].y for r in rs if r in recs_all])
            return np.bincount(y[y < 4], minlength=4)[:4].tolist()
        fold_info.append({**f, "n_patients_test": len(f["test"]),
                          "n_patients_train_all": len(f["train_all"]),
                          "class_counts_test_NSVF": cc(f["test"]),
                          "class_counts_refit_train_NSVF": cc(f["refit_train"]),
                          "inner_class_counts_NSVF": [cc(s["val"]) for s in f["inner"]]})
    atomic_write_json(ctx.tables("r2_nested_cv_folds.json"),
                      {"search_space": space, "folds": fold_info,
                       "status": "EXPLORATORY: context design was motivated by earlier DS-2 analysis"})
    trials, refits = [], []
    for arm in PRIORITY_ARMS:
        for f in folds:
            scores = []
            for ci, hp in enumerate(space):
                cfg = with_hparams(ctx.cfg, hp)
                inner_scores = []
                for s in f["inner"]:
                    r = train_arm_seeds(ctx, "E3", f"nested_o{f['outer_fold']}_c{ci}_i{s['inner_fold']}",
                                        [arm], [0], [("mitdb", s["train"], False)],
                                        [("mitdb", s["val"], False)], {}, cfg=cfg,
                                        extra={"nested": "inner"})[0]
                    inner_scores.append(r["best_val_macro_f1"])
                    trials.append({"arm": arm, "outer_fold": f["outer_fold"], "config": ci, **hp,
                                   "inner_fold": s["inner_fold"], "inner_train": ";".join(s["train"]),
                                   "inner_val": ";".join(s["val"]), "run_id": r["run_id"],
                                   "inner_val_macro_f1": r["best_val_macro_f1"],
                                   "best_epoch": r["best_epoch"]})
                scores.append(float(np.mean(inner_scores)))
            best = int(np.argmax(scores))                # first config on ties
            cfg = with_hparams(ctx.cfg, space[best])
            res = train_arm_seeds(ctx, "E3", f"nested_o{f['outer_fold']}_refit", [arm], ctx.seeds("cv"),
                                  [("mitdb", f["refit_train"], False)], [("mitdb", f["refit_val"], False)],
                                  {"nested_outer_test": ([("mitdb", f["test"], False)], None, None)},
                                  cfg=cfg, extra={"nested": "refit"})
            for r in res:
                r["selected_config"] = best
                r["outer_fold"] = f["outer_fold"]
            refits += res
            trials.append({"arm": arm, "outer_fold": f["outer_fold"], "config": best,
                           "selected": True, "mean_inner_val_macro_f1": scores[best],
                           "all_config_means": ";".join(f"{x:.4f}" for x in scores)})
    write_table(ctx.tables("r2_nested_cv_trials.csv"), trials)
    splits = [f"nested_o{f['outer_fold']}_refit" for f in folds]
    by_arm, summ = {}, []
    for arm in PRIORITY_ARMS:
        runs = r2_runs(ctx, refits, arm, "nested_outer_test", splits)
        by_arm[arm] = runs
        if runs:
            summ.append(summarise_runs(ctx, runs, ("E3", arm), {
                "experiment": "R2-E3", "protocol": "nested_cv_strict_DS1", "eval": "pooled_out_of_fold",
                "arm": arm, "level": "pooled", "claim_status": "EXPLORATORY"}))
    # per-beat pooled out-of-fold predictions
    import pandas as pd
    frames = []
    for arm, runs in by_arm.items():
        for r in runs:
            frames.append(pd.DataFrame({"arm": arm, "seed": r["seed"], "beat_id": r["beat_id"],
                                        "record": r["record"], "patient": r["patient"],
                                        "y_true": r["y"], "y_pred": r["pred"],
                                        **{f"p_{c}": r["probs"][:, i] for i, c in enumerate("NSVF")}}))
    df = pd.concat(frames) if frames else pd.DataFrame(columns=["arm", "seed", "beat_id"])
    write_table(ctx.tables("r2_nested_cv_predictions.csv.gz"), df)
    # fold-level and seed-level rows
    from ecg_r2.metrics import confusion, summary_from_confusion
    for r in refits:
        m = r["evals"].get("nested_outer_test")
        if m:
            summ.append({"experiment": "R2-E3", "protocol": "nested_cv_strict_DS1",
                         "eval": f"outer_fold_{r['outer_fold']}", "arm": r["arm"], "level": "fold x seed",
                         "seed": r["seed"], "selected_config": r["selected_config"],
                         "macro_f1": m["macro_f1"], "n_beats": m["n_beats"],
                         "claim_status": "EXPLORATORY"})
    for arm, runs in by_arm.items():
        for r in runs:
            sm = summary_from_confusion(confusion(r["y"], r["pred"]))
            summ.append({"experiment": "R2-E3", "protocol": "nested_cv_strict_DS1",
                         "eval": "pooled_out_of_fold", "arm": arm, "level": "seed",
                         "seed": r["seed"], "macro_f1": sm["macro_f1"], "claim_status": "EXPLORATORY"})
    pairs = paired_rows(ctx, E7_COMPARISONS, by_arm, ("E3",),
                        {"experiment": "R2-E3", "eval": "pooled_out_of_fold",
                         "claim_status": "EXPLORATORY"}, family="E3 nested CV comparisons")
    for p in pairs:
        p["level"] = "paired comparison"
    write_table(ctx.tables("r2_nested_cv_summary.csv"), summ + pairs)
    ctx.memo["e3_by_arm"] = by_arm
    return {"n_trials": len(trials), "n_refits": len(refits)}
