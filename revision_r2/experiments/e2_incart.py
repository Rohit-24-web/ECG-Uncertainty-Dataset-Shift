"""R2-E2: patient-disjoint INCART aggregation (Reviewer 1, comment 1; supersedes R1 E5).

Arms: strict DS-1-only and strict DS-1 + INCART (pre-specified patient partition), causal RR
and causal context, the same seeds. Every arm is evaluated on the SAME held-out INCART
patients, the corrected MIT-BIH test patients (DS-2 without 202) and SVDB. The aggregated-
minus-DS-1-only difference is paired on identical beats with patient-cluster intervals.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from ecg_r2.constants import INCART_EXPECTED_RECORD_COUNTS
from ecg_r2.io import read_table, write_table
from ecg_r2.status import NotApplicable

from .common import (Ctx, paired_rows, r1_runs, r2_runs, runs_rows, summarise_runs,
                     train_arm_seeds)

ARMS2 = ["C_rr_causal", "E_ctx_causal"]


class PartitionInfeasible(RuntimeError):
    pass


def run(ctx: Ctx) -> Dict:
    d = ctx.data
    d.need("mitdb", "incart")
    rep = d.incart_report
    if not rep.get("complete"):
        raise PartitionInfeasible(f"INCART patient mapping incomplete: {rep}")
    man = json.loads(ctx.tables("r2_corrected_split_manifest.json").read_text())
    part, counts = man["incart_partition_records"], man["incart_partition_counts"]
    if counts != INCART_EXPECTED_RECORD_COUNTS:
        raise PartitionInfeasible(
            f"record counts {counts} differ from the pre-specified {INCART_EXPECTED_RECORD_COUNTS}; "
            "the partition is NOT changed here. A new partition must be pre-specified before fitting.")
    s12 = ctx.memo["strict_ds12"]
    rec = lambda p: [r for _, r in p]  # noqa: E731
    evals = {"incart_test": ([("incart", part["test"], True)], None, None),
             "ds2_strict": ([("mitdb", rec(s12["test"]), False)], None, None)}
    if d.has("svdb"):
        evals["svdb_all"] = ([("svdb", d.records["svdb"], True)], None, None)
    res = {}
    res["ds1only"] = train_arm_seeds(ctx, "E2", "e2_ds1only", ARMS2, ctx.seeds("aux"),
                                     [("mitdb", rec(s12["train"]), False)],
                                     [("mitdb", rec(s12["val"]), False)], evals)
    res["aggregated"] = train_arm_seeds(ctx, "E2", "e2_aggregated", ARMS2, ctx.seeds("aux"),
                                        [("mitdb", rec(s12["train"]), False), ("incart", part["train"], True)],
                                        [("mitdb", rec(s12["val"]), False), ("incart", part["val"], True)],
                                        evals)
    rows = runs_rows(res["ds1only"], "R2-E2", "strict_DS1_only") + \
        runs_rows(res["aggregated"], "R2-E2", "strict_DS1_plus_INCART")
    write_table(ctx.tables("r2_incart_aggregation_runs.csv"), rows)
    summ, pairs = [], []
    for ev in evals:
        by = {}
        for arm in ARMS2:
            for proto in ("ds1only", "aggregated"):
                runs = r2_runs(ctx, res[proto], arm, ev)
                by[f"{arm}|{proto}"] = runs
                if runs:
                    summ.append(summarise_runs(ctx, runs, ("E2", proto, ev, arm), {
                        "experiment": "R2-E2", "protocol": proto, "eval": ev, "arm": arm,
                        "n_patients": int(len(np.unique(runs[0]["cluster"]))),
                        "grouping_unit": d.reg.grouping_unit(
                            "incart" if ev.startswith("incart") else
                            "svdb" if ev.startswith("svdb") else "mitdb")}))
        comps = [(f"{arm}|aggregated", f"{arm}|ds1only", f"{arm}: DS-1+INCART minus DS-1 only")
                 for arm in ARMS2]
        pairs += paired_rows(ctx, comps, by, ("E2", ev), {"experiment": "R2-E2", "eval": ev},
                             family=f"E2 aggregation {ev}")
    # descriptive: R1's record-level aggregation (potentially contaminated, superseded)
    for f in sorted((ctx.r1_root() / "tables").glob("r1_E5_*_summary.csv")):
        df = read_table(f)
        for _, r in df.iterrows():
            summ.append({"experiment": "R1-E5 (superseded)", "protocol": f"R1 {f.stem}",
                         "eval": r.get("eval"), "arm": r.get("arm"), "macro_f1": r.get("macro_f1"),
                         "macro_f1_ci_low": r.get("macro_f1_ci_low"),
                         "macro_f1_ci_high": r.get("macro_f1_ci_high"),
                         "note": "R1 record-level INCART split: 16 of 22 test patients also in "
                                 "training/validation; different evaluation population; descriptive only"})
    write_table(ctx.tables("r2_incart_aggregation_summary.csv"), summ)
    write_table(ctx.tables("r2_incart_aggregation_paired.csv"), pairs)
    return {"n_runs": sum(len(v) for v in res.values()), "n_pairs": len(pairs)}
