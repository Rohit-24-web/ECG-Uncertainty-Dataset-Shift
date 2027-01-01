"""R2-E5: corrected statistics (Reviewer 1, comment 4).

1. Recomputes every R1 classification table (E1-E5, and the manuscript's earlier DS-2 results
   that R1 E8 re-analysed) from the saved prediction files with the patient-cluster bootstrap
   (MIT-BIH 201/202 grouped, INCART patients, SVDB records), the explicit estimands and the
   missing-class convention of ecg_r2.metrics.
2. Writes r2_bootstrap_diagnostics.csv (replicates, clusters, valid replicates, replicates
   missing each class) for every summary row of every R2 table.
3. consolidate(): merges all corrected interval rows of all experiments into
   r2_corrected_bootstrap_summary.csv and pairs R1's published intervals with the corrected
   ones in r2_original_vs_corrected_results.csv (Table 15: R1 averaged seed-specific interval
   endpoints; R2 recomputes the interval of the seed mean per replicate).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ecg_r2.constants import ARMS, DS2, EXTRA_COMPARISONS
from ecg_r2.io import read_table, write_table

from .common import Ctx, paired_rows, r1_runs, summarise_runs

R1_GROUPS = [  # (R1 experiment, R1 split(s), R1 eval name, database, seeds kind, label)
    ("E1", [f"cv{i}" for i in range(5)], "cvtest", "mitdb", "cv", "E1_cv"),
    ("E2", ["ds12"], "ds2", "mitdb", "main", "E2_ds12"),
    ("E2", ["ds12"], "incart", "incart", "main", "E2_ds12"),
    ("E2", ["ds12"], "svdb", "svdb", "main", "E2_ds12"),
    ("E2", ["ds12"], "ds2_det", "mitdb", "main", "E2_ds12"),
    ("E2", ["ds12"], "incart_det", "incart", "main", "E2_ds12"),
    ("E2", ["ds12"], "svdb_det", "svdb", "main", "E2_ds12"),
    ("E3", ["swap"], "ds1", "mitdb", "aux", "E3_swap"),
    ("E4", ["ds12det"], "ds2", "mitdb", "aux", "E4_detector_peaks"),
    ("E4", ["ds12det"], "incart", "incart", "aux", "E4_detector_peaks"),
    ("E4", ["ds12det"], "svdb", "svdb", "aux", "E4_detector_peaks"),
    ("E5", ["agg"], "ds2", "mitdb", "aux", "E5_agg"),
    ("E5", ["agg"], "incart_heldout", "incart", "aux", "E5_agg"),
    ("E5", ["agg"], "svdb", "svdb", "aux", "E5_agg"),
    ("E5", ["ds1only"], "ds2", "mitdb", "aux", "E5_ds1only"),
    ("E5", ["ds1only"], "incart_heldout", "incart", "aux", "E5_ds1only"),
    ("E5", ["ds1only"], "svdb", "svdb", "aux", "E5_ds1only"),
]


def r1_recompute(ctx: Ctx) -> List[Dict]:
    rows, pairs = [], []
    for exp, splits, ev, db, sk, label in R1_GROUPS:
        if db != "mitdb" and not ctx.data.has(db):
            continue
        by_arm = {}
        for arm in ARMS:
            runs = r1_runs(ctx, exp, arm, splits, ev, ctx.seeds(sk), ctx.data.patient, db)
            if not runs:
                continue
            by_arm[arm] = runs
            note = "R1 aggregation split shares INCART patients (superseded by R2-E2)" if exp == "E5" else ""
            rows.append(summarise_runs(ctx, runs, ("E5", label, ev, arm), {
                "experiment": "R2-E5", "source": f"R1 {label} predictions (read only)",
                "protocol": f"R1_{label}", "eval": ev, "arm": arm, "database": db,
                "grouping_unit": ctx.data.reg.grouping_unit(db), "note": note}))
        if by_arm:
            pairs += paired_rows(ctx, EXTRA_COMPARISONS, by_arm, ("E5", label, ev),
                                 {"experiment": "R2-E5", "protocol": f"R1_{label}", "eval": ev},
                                 family=f"R1 {label} {ev} extra comparisons")
    ctx.memo["e5_pairs"] = pairs
    return rows


def r1_e8_manuscript(ctx: Ctx) -> List[Dict]:
    """The manuscript's earlier DS-2 runs (as R1 E8): predictions in the old outputs are in
    DS-2 beat order; the record of each beat is rebuilt with R1's own extraction code."""
    from ecg_r2.r1_resolver import ensure_snapshot_on_path
    ensure_snapshot_on_path()
    old = Path(ctx.settings.paths.old_outputs) / "results"
    if not (old / "tables").exists() or "mitdb" not in ctx.data.dirs:
        return []
    from revision_r1.beats import Pipeline, load_records
    m = load_records(ctx.data.dirs["mitdb"], "mitdb", DS2, ctx.cfg, ctx.out / "cache" / "r1_beats",
                     Pipeline())
    rec = np.concatenate([np.full(int((m[r].y < 4).sum()), r) for r in DS2])
    y_ref = np.concatenate([m[r].y[m[r].y < 4] for r in DS2])
    by_label: Dict[str, List[Dict]] = {}
    for f in sorted((old / "tables").glob("*.csv")):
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
            p = old / "predictions" / f"{r['experiment_id']}_test.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            if len(z["y_true"]) != len(y_ref) or not np.array_equal(z["y_true"], y_ref):
                continue
            by_label.setdefault(lab, {})[int(r["seed"])] = {
                "y": z["y_true"].astype(np.int64), "pred": z["y_pred"].astype(np.int64),
                "record": rec, "cluster": np.array([ctx.data.patient("mitdb", x) for x in rec]),
                "probs": z["probs"] if "probs" in z.files else np.eye(4)[z["y_pred"]],
                "mc_entropy": z["mc_entropy"] if "mc_entropy" in z.files else np.zeros(len(rec))}
    rows = []
    for lab, d in sorted(by_label.items()):
        runs = [d[s] for s in sorted(d)]
        rows.append(summarise_runs(ctx, runs, ("E5m", lab), {
            "experiment": "R2-E5", "source": "manuscript DS-2 predictions (earlier rounds)",
            "protocol": "manuscript_DS12", "eval": "ds2", "arm": lab, "database": "mitdb",
            "grouping_unit": "patient"}))
    return rows


def diagnostics(ctx: Ctx) -> List[Dict]:
    rows = []
    for f in sorted((ctx.out / "tables").glob("r2_*.csv")):
        df = read_table(f)
        if df.empty or "n_boot" not in df.columns:
            continue
        for _, r in df.iterrows():
            if pd.isna(r.get("n_boot")):
                continue
            d = {"table": f.name, **{k: r.get(k) for k in ("experiment", "protocol", "eval", "arm",
                                                           "detector", "comparison", "analysis")
                                     if k in df.columns}}
            for k in ("n_boot", "macro_f1_n_valid", "n_boot_valid", "n_clusters", "n_clusters_ref",
                      "n_clusters_shift", "n_seeds", "n_beats", "reps_missing_N", "reps_missing_S",
                      "reps_missing_V", "reps_missing_F", "resampling"):
                if k in df.columns:
                    d[k] = r.get(k)
            rows.append(d)
    return rows


def consolidate(ctx: Ctx) -> Dict:
    keep = ["experiment", "source", "protocol", "eval", "arm", "detector", "comparison",
            "category", "analysis", "model_set", "estimand", "macro_f1", "macro_f1_ci_low",
            "macro_f1_ci_high", "macro_f1_ci_hier_low", "macro_f1_ci_hier_high", "auroc", "ci_low",
            "ci_high", "ci_hier_low", "ci_hier_high", "n_seeds", "n_clusters", "n_clusters_ref",
            "n_clusters_shift", "n_beats", "n_boot", "ci_method", "resampling", "grouping_unit"]
    parts = []
    for f in sorted((ctx.out / "tables").glob("r2_*.csv")):
        if f.name in ("r2_corrected_bootstrap_summary.csv", "r2_original_vs_corrected_results.csv",
                      "r2_bootstrap_diagnostics.csv"):
            continue
        df = read_table(f)
        if df.empty or not ({"macro_f1_ci_low", "ci_low"} & set(df.columns)):
            continue
        has_ci = pd.Series(False, index=df.index)
        for c in ("macro_f1_ci_low", "ci_low"):
            if c in df.columns:
                has_ci |= df[c].notna()
        df = df[has_ci]
        df = df[[c for c in keep if c in df.columns]].copy()
        df.insert(0, "source_table", f.name)
        parts.append(df)
    allr = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["source_table"] + keep)
    write_table(ctx.tables("r2_corrected_bootstrap_summary.csv"), allr)
    write_table(ctx.tables("r2_bootstrap_diagnostics.csv"), diagnostics(ctx))
    # original vs corrected
    ovc = []
    r1t = ctx.r1_root() / "tables"
    cur = read_table(ctx.tables("r2_r1_recomputed_summary.csv"))
    for f in sorted(r1t.glob("r1_E*_summary.csv")):
        if "E6" in f.name or "E7" in f.name:
            continue
        old = read_table(f)
        for _, o in old.iterrows():
            label = str(o.get("protocol"))
            m = cur[(cur.get("protocol", pd.Series(dtype=str)) == f"R1_{label}") &
                    (cur.get("eval", pd.Series(dtype=str)) == o.get("eval")) &
                    (cur.get("arm", pd.Series(dtype=str)) == o.get("arm"))] if not cur.empty else cur
            n = m.iloc[0] if len(m) else {}
            ovc.append({"table": f.name, "protocol": label, "eval": o.get("eval"), "arm": o.get("arm"),
                        "metric": "macro_f1",
                        "r1_point": o.get("macro_f1"), "r1_ci_low": o.get("macro_f1_ci_low"),
                        "r1_ci_high": o.get("macro_f1_ci_high"),
                        "r1_method": "record bootstrap (201/202 separate), R1 macro convention",
                        "r2_point": n.get("macro_f1") if len(m) else None,
                        "r2_ci_low": n.get("macro_f1_ci_low") if len(m) else None,
                        "r2_ci_high": n.get("macro_f1_ci_high") if len(m) else None,
                        "r2_point_r1_convention": n.get("macro_f1_r1conv") if len(m) else None,
                        "r2_method": "patient-cluster bootstrap (201/202 grouped), present-or-predicted macro",
                        "status": "recomputed" if len(m) else "R1 predictions not available"})
    e6_old = read_table(r1t / "r1_E6_preprocessing_and_ladder_summary.csv")
    e6_new = read_table(ctx.tables("r2_shift_ladder_summary.csv"))
    for _, o in e6_old.iterrows():
        m = e6_new[(e6_new.get("model_set", pd.Series(dtype=str)) == "R1_original") &
                   (e6_new.get("arm", pd.Series(dtype=str)) == o.get("arm")) &
                   (e6_new.get("r1_comparison", pd.Series(dtype=str)) == o.get("comparison")) &
                   (e6_new.get("detector", pd.Series(dtype=str)) == o.get("detector"))] if not e6_new.empty else e6_new
        n = m.iloc[0] if len(m) else {}
        ovc.append({"table": "r1_E6_preprocessing_and_ladder_summary.csv (Table 15)",
                    "protocol": "R1 E6", "eval": o.get("comparison"), "arm": o.get("arm"),
                    "detector": o.get("detector"), "metric": "AUROC (mean over 5 seeds)",
                    "r1_point": o.get("auroc"), "r1_ci_low": o.get("ci_low"), "r1_ci_high": o.get("ci_high"),
                    "r1_method": "per-seed record bootstrap (1000), CI ENDPOINTS AVERAGED over seeds (invalid)",
                    "r2_point": n.get("auroc") if len(m) else None,
                    "r2_ci_low": n.get("ci_low") if len(m) else None,
                    "r2_ci_high": n.get("ci_high") if len(m) else None,
                    "r2_method": "patient-cluster bootstrap of the seed-mean AUROC, joint/independent as designed",
                    "status": "recomputed" if len(m) else "not recomputed (E6 not run or model unavailable)"})
    write_table(ctx.tables("r2_original_vs_corrected_results.csv"), ovc)
    return {"n_summary_rows": int(len(allr)), "n_original_vs_corrected": len(ovc)}


def run(ctx: Ctx) -> Dict:
    rows = r1_recompute(ctx)
    rows += r1_e8_manuscript(ctx)
    write_table(ctx.tables("r2_r1_recomputed_summary.csv"), rows)
    write_table(ctx.tables("r2_r1_recomputed_paired_extra.csv"), ctx.memo.get("e5_pairs", []))
    out = consolidate(ctx)
    out["n_r1_rows"] = len(rows)
    if not rows:
        out["_status"] = "PARTIAL"
        out["_detail"] = "no R1 prediction files found; only R2 tables consolidated"
    return out
