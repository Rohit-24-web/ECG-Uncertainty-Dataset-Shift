"""R2-E7: RR and context comparisons, recounted (Reviewer 1, comment 5).

Five comparisons (constants.E7_COMPARISONS) on each evaluation set separately, for the R1
predictions (corrected statistics) and the R2 strict predictions; Holm within each
(protocol, evaluation set) family of five. r2_significant_improvements.csv counts, by
machine, the sets on which each comparison is significantly POSITIVE after Holm, and lists
the R1 table counts (R1 statistics) next to them, which resolves the Table 11 statement:
in R1's own tables causal context beat causal RR on 2 of 5 sets (SVDB, swap) while full
context beat non-causal RR on 3 of 5 (INCART Holm p = 0.044, SVDB, swap).
Non-significant differences are reported as such and never as equivalence.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from ecg_r2.constants import E7_COMPARISONS
from ecg_r2.io import read_table, write_table

from .common import Ctx, paired_rows

SETS = {  # protocol -> [(label, group key in E1 groups)]
    "R1_original_corrected_stats": [("CV (DS-1 out-of-fold)", ("R1_original", "cv_oof")),
                                    ("DS-2", ("R1_original", "ds2")),
                                    ("INCART", ("R1_original", "incart")),
                                    ("SVDB", ("R1_original", "svdb")),
                                    ("swap (DS-1)", ("R1_original", "ds1_swap"))],
    "R2_strict": [("CV (DS-1 out-of-fold)", ("R2_strict", "cv_oof")),
                  ("DS-2", ("R2_strict", "ds2_strict")),
                  ("INCART", ("R2_strict", "incart_all")),
                  ("SVDB", ("R2_strict", "svdb_all")),
                  ("swap (DS-1)", ("R2_strict", "ds1_strict"))],
}
R1_TABLE_FILES = {"CV (DS-1 out-of-fold)": "r1_E1_cv_cvtest_paired.csv",
                  "DS-2": "r1_E2_ds12_ds2_paired.csv", "INCART": "r1_E2_ds12_incart_paired.csv",
                  "SVDB": "r1_E2_ds12_svdb_paired.csv", "swap (DS-1)": "r1_E3_swap_ds1_paired.csv"}


def r1_table_counts(r1_tables) -> List[Dict]:
    """Rows of R1's published paired tables for the five comparisons (R1 statistics)."""
    rows = []
    for label, fname in R1_TABLE_FILES.items():
        df = read_table(r1_tables / fname)
        if df.empty:
            continue
        for a, b, q in E7_COMPARISONS:
            m = df[(df["a"] == a) & (df["b"] == b)]
            if len(m):
                r = m.iloc[0]
                rows.append({"protocol": "R1_tables_as_published (R1 statistics)", "eval_set": label,
                             "a": a, "b": b, "question": q, "difference": r["difference"],
                             "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                             "p_value": r["p_bootstrap"], "p_holm": r["p_holm"],
                             "family": f"R1 {fname} (8 comparisons, Holm over 8)",
                             "significant_holm_0.05": bool(r["p_holm"] < 0.05),
                             "source_table": fname})
    return rows


def count(rows: List[Dict]) -> List[Dict]:
    df = pd.DataFrame(rows)
    out = []
    if df.empty:
        return out
    for (proto, a, b, q), g in df.groupby(["protocol", "a", "b", "question"], sort=False):
        g = g[g.get("p_holm").notna()] if "p_holm" in g else g.iloc[0:0]
        sig = g[g["p_holm"] < 0.05]
        pos = sig[sig["difference"] > 0]
        neg = sig[sig["difference"] < 0]
        st = f"{q}: significant improvement on {len(pos)} of {len(g)} evaluation sets"
        if len(pos):
            st += f" ({'; '.join(pos['eval_set'].astype(str))})"
        if len(neg):
            st += f"; significantly worse on {len(neg)} ({'; '.join(neg['eval_set'].astype(str))})"
        if len(g) - len(sig):
            st += (f"; {len(g) - len(sig)} difference(s) not significant after Holm correction "
                   "(not evidence of equivalence)")
        out.append({"protocol": proto, "a": a, "b": b, "question": q, "statement": st,
                    "n_sets_tested": int(len(g)),
                    "n_significant_improvements": int(len(pos)),
                    "n_significant_deteriorations": int(len(neg)),
                    "n_not_significant": int(len(g) - len(sig)),
                    "sets_improved": "; ".join(pos["eval_set"].astype(str)),
                    "sets_worse": "; ".join(neg["eval_set"].astype(str))})
    return out


def run(ctx: Ctx) -> Dict:
    groups = ctx.memo.get("e1_groups")
    if not groups:
        from .common import e1_results
        from .e1_strict_mitbih import collect
        groups = collect(ctx, e1_results(ctx))
    rows = []
    for proto, sets in SETS.items():
        for label, key in sets:
            by_arm = groups.get(key, {})
            if not any(by_arm.values()):
                continue
            rows += [dict(r, eval_set=label) for r in
                     paired_rows(ctx, E7_COMPARISONS, by_arm, ("E7", proto, label),
                                 {"experiment": "R2-E7", "protocol": proto}, family=f"{proto} {label}")]
    e3 = ctx.memo.get("e3_by_arm")
    if e3:
        rows += [dict(r, eval_set="nested CV (DS-1 out-of-fold)", claim_status="EXPLORATORY") for r in
                 paired_rows(ctx, E7_COMPARISONS, e3, ("E7", "nested"),
                             {"experiment": "R2-E7", "protocol": "R2_nested_cv"}, family="R2 nested CV")]
    r1rows = r1_table_counts(ctx.r1_root() / "tables")
    allrows = rows + r1rows
    write_table(ctx.tables("r2_rr_context_comparisons.csv"), allrows)
    write_table(ctx.tables("r2_significant_improvements.csv"), count([r for r in allrows if r.get("status", "ok") == "ok" or "status" not in r]))
    return {"n_comparisons": len(rows), "n_r1_table_rows": len(r1rows)}
