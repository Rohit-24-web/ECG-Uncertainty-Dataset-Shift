"""Reports, figures, LaTeX tables and the manuscript map, generated from the result tables.

Nothing here invents a number: every number comes from a table produced by the run, and a
missing table is reported as missing ("NOT COMPUTED"), never filled in.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .io import atomic_write_json, atomic_write_text, read_table, sha256_file, write_table

NC = "NOT COMPUTED (run the required mode first)"

COMMENTS = {
    1: ("Patient independence (201/202, INCART record-level split)",
        ["R2-P", "R2-E1", "R2-E2"],
        ["r2_original_leakage_audit.csv", "r2_patient_disjointness_report.csv",
         "r2_mitbih_sensitivity_summary.csv", "r2_mitbih_sensitivity_paired.csv",
         "r2_incart_aggregation_summary.csv", "r2_incart_aggregation_paired.csv"]),
    2: ("Context model: nested CV or exploratory claims", ["R2-E3"],
        ["r2_nested_cv_summary.csv", "r2_nested_cv_trials.csv"]),
    3: ("Patient-shift experiment (DS-2 halves)", ["R2-E4", "R2-E6"],
        ["r2_patient_shift_summary.csv", "r2_shift_ladder_summary.csv"]),
    4: ("Statistics: patient-cluster bootstrap, no endpoint averaging, paired resampling",
        ["R2-E5", "R2-E6"],
        ["r2_corrected_bootstrap_summary.csv", "r2_bootstrap_diagnostics.csv",
         "r2_preprocessing_paired.csv", "r2_original_vs_corrected_results.csv"]),
    5: ("Interpretation: no equivalence claims; Table 11 counts", ["R2-E7"],
        ["r2_rr_context_comparisons.csv", "r2_significant_improvements.csv"]),
    6: ("R-peak consistency: same matched beats, common extraction", ["R2-E8"],
        ["r2_peak_matching_audit.csv", "r2_peak_matching_coverage.csv",
         "r2_matched_classification.csv", "r2_detector_shift_summary.csv"]),
}

MANUSCRIPT_MAP = [
    ("Abstract", "R2-E1, R2-E2, R2-E7", "r2_mitbih_sensitivity_summary.csv; r2_significant_improvements.csv",
     "Replace any statement that context/RR effects are equivalent or established; report strict-protocol numbers; call context results exploratory."),
    ("Section 3.3 (data, splits)", "R2-P, R2-E1", "r2_patient_mapping.csv; r2_corrected_split_manifest.json",
     "State that records 201 and 202 are one subject; describe the strict protocol and the patient-level INCART partition."),
    ("Section 3.7", "R2-E4, R2-E6", "r2_patient_shift_summary.csv; r2_shift_ladder_summary.csv",
     "Rename the DS-2 halves comparison 'held-out cohort heterogeneity'; describe the familiar-vs-unseen design with guard intervals."),
    ("Section 3.11 (statistics)", "R2-E5", "r2_statistical_methods.md",
     "Patient-cluster bootstrap, seed-conditional and hierarchical intervals, joint resampling for paired designs, null-shift test, Holm families, estimands, missing-class convention."),
    ("Section 4.6", "R2-E1, R2-E2", "r2_mitbih_sensitivity_*.csv; r2_incart_aggregation_*.csv",
     "Report strict results beside the original ones; mark R1 aggregation as superseded (patient overlap)."),
    ("Section 4.7", "R2-E7, R2-E3", "r2_rr_context_comparisons.csv; r2_nested_cv_summary.csv",
     "Recount significant improvements per comparison; no equivalence; context findings exploratory."),
    ("Section 4.8", "R2-E6, R2-E8", "r2_shift_ladder_summary.csv; r2_detector_shift_summary.csv",
     "Separate preprocessing sensitivity, held-out heterogeneity, familiar-vs-unseen and cross-database separation; no AUROC subtraction; restrict to tested conditions."),
    ("Table 9", "R2-E1", "r2_mitbih_sensitivity_summary.csv", "Add strict-protocol rows and patient-cluster intervals."),
    ("Table 10", "R2-E2", "r2_incart_aggregation_summary.csv; r2_incart_aggregation_paired.csv",
     "Replace record-level aggregation by the patient-disjoint analysis with paired differences."),
    ("Table 11", "R2-E7", "r2_rr_context_comparisons.csv; r2_significant_improvements.csv",
     "Report the five comparisons per set with Holm p; correct the '2 of 5' statement (full context: 3 of 5 in R1 tables)."),
    ("Table 12", "R2-E8", "r2_matched_classification.csv; r2_peak_matching_coverage.csv",
     "Recompute on common matched beats (AA/AD/DD); report coverage separately."),
    ("Table 13", "R2-E5", "r2_corrected_bootstrap_summary.csv; r2_original_vs_corrected_results.csv",
     "Replace intervals with patient-cluster intervals and stated estimands."),
    ("Table 15", "R2-E6", "r2_shift_ladder_summary.csv; r2_original_vs_corrected_results.csv",
     "Replace averaged CI endpoints with the corrected seed-mean intervals; add categories."),
    ("Figures for shift ladder / patient shift", "R2-E6, R2-E4", "figures/fig_r2_e6_shift_ladder.*",
     "Redraw from corrected tables; relabel DS-2 halves."),
    ("Discussion and Conclusion", "all", "r2_final_results_report.md; r2_limitations.md",
     "Remove unsupported claims (see list); restrict conclusions to tested models, datasets, detectors and conditions."),
    ("Data availability / reproducibility", "R2-E9", "ECG_R2_RESULTS_BUNDLE.zip; ECG_R2_PREDICTIONS.zip",
     "Cite the R2 archives once deposited by the authors (R2 uploads nothing)."),
]

UNSUPPORTED_CLAIMS = [
    "Any statement that DS-2 contains only patients unseen during development (202 = 201's subject; 201 was in validation).",
    "Any statement that the DS-2 halves comparison measures familiar-versus-unseen patient detection.",
    "Any claim of equivalence, equal effectiveness or non-inferiority based on a non-significant difference.",
    "'Context improves on 2 of 5 sets' without naming the comparison (causal vs causal RR) and without the full-context count.",
    "Any claim that R1's INCART aggregation was evaluated on unseen patients.",
    "Any universal conclusion that preprocessing or database differences dominate shift, or a share obtained by subtracting AUROCs.",
    "Any description of matched-beat classification as end-to-end performance.",
    "Any claim that the context model was validated independently of DS-2 (nested CV is exploratory evidence only).",
]


def fmt(x, nd: int = 3) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "NA"
    return "NA" if not math.isfinite(x) else f"{x:.{nd}f}"


def ci(row, point="macro_f1", lo=None, hi=None) -> str:
    lo = lo or f"{point}_ci_low"
    hi = hi or f"{point}_ci_high"
    return f"{fmt(row.get(point))} [{fmt(row.get(lo))}, {fmt(row.get(hi))}]"


# --------------------------------------------------------------------------- #
# LaTeX
# --------------------------------------------------------------------------- #
def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    esc = lambda s: str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")  # noqa: E731
    cols = list(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", f"\\caption{{{esc(caption)}}}",
             f"\\label{{{label}}}", r"\begin{tabular}{" + "l" * len(cols) + "}", r"\hline",
             " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt(v) if isinstance(v, (float, np.floating)) else esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_tables(out: Path) -> List[str]:
    T = out / "tables"
    made = []
    specs = [
        ("r2_mitbih_sensitivity_summary.csv", ["protocol", "eval", "arm", "n_patients", "macro_f1",
                                               "macro_f1_ci_low", "macro_f1_ci_high", "n_seeds"],
         "MIT-BIH: original vs strict protocol (macro-F1, patient-cluster 95% CI)", "tab:r2_e1"),
        ("r2_incart_aggregation_paired.csv", ["eval", "a", "b", "difference", "ci_low", "ci_high",
                                              "p_value", "p_holm", "n_clusters"],
         "Patient-disjoint INCART aggregation: paired macro-F1 differences", "tab:r2_e2"),
        ("r2_rr_context_comparisons.csv", ["protocol", "eval_set", "question", "difference", "ci_low",
                                           "ci_high", "p_holm"],
         "RR and context comparisons per evaluation set (Holm within set)", "tab:r2_e7"),
        ("r2_significant_improvements.csv", ["protocol", "question", "n_sets_tested",
                                             "n_significant_improvements", "n_significant_deteriorations",
                                             "sets_improved"],
         "Number of evaluation sets with a significant improvement", "tab:r2_e7_counts"),
        ("r2_matched_classification.csv", ["eval", "arm", "condition", "n_common_beats", "macro_f1",
                                           "macro_f1_ci_low", "macro_f1_ci_high"],
         "Matched-beat classification on common beats (AA/AD/DD)", "tab:r2_e8"),
        ("r2_shift_ladder_summary.csv", ["category", "comparison", "model_set", "arm", "detector",
                                         "auroc", "ci_low", "ci_high"],
         "Corrected shift ladder (seed-mean AUROC, patient-cluster 95% CI)", "tab:r2_e6"),
    ]
    (T / "latex").mkdir(parents=True, exist_ok=True)
    for f, cols, cap, lab in specs:
        df = read_table(T / f)
        if df.empty:
            continue
        df = df[[c for c in cols if c in df.columns]]
        if "condition" in df.columns:
            df = df[df["condition"].notna()]
        if "macro_f1" in df.columns:
            df = df[df["macro_f1"].notna()]
        atomic_write_text(T / "latex" / f.replace(".csv", ".tex"), to_latex(df, cap, lab))
        made.append(f)
    return made


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _err(p, lo, hi):
    """Error-bar lengths; a percentile interval need not contain the point estimate, so the
    bar is clipped at the point (the full interval is in the table)."""
    return [[max(0.0, float(p) - float(lo))], [max(0.0, float(hi) - float(p))]]


def figures(out: Path) -> Dict[str, Dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, F = out / "tables", out / "figures"
    F.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    src = {}

    def save(fig, name, table):
        for ext in ("pdf", "png"):
            fig.savefig(F / f"{name}.{ext}", dpi=400 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)
        src[name] = {"table": table, "sha256": sha256_file(T / table)}

    df = read_table(T / "r2_mitbih_sensitivity_summary.csv")
    if not df.empty and "macro_f1" in df.columns:
        sel = df[df["eval"].isin(["ds2", "ds2_strict"]) & df["macro_f1"].notna()]
        if len(sel):
            protos = [p for p in ("R1_original", "R1_test_only_excl202", "R2_strict") if p in set(sel["protocol"])]
            arms = sorted(set(sel["arm"]))
            fig, ax = plt.subplots(figsize=(3.5, 0.3 * len(arms) * len(protos) + 0.8))
            markers = {"R1_original": "o", "R1_test_only_excl202": "s", "R2_strict": "D"}
            y = 0
            ticks, labels = [], []
            for a in arms:
                for p in protos:
                    r = sel[(sel["arm"] == a) & (sel["protocol"] == p)]
                    if len(r):
                        r = r.iloc[0]
                        ax.errorbar(r["macro_f1"], y, xerr=_err(r["macro_f1"], r["macro_f1_ci_low"], r["macro_f1_ci_high"]),
                                    fmt=markers[p], color="black" if p == "R2_strict" else "#6B6B6B",
                                    ms=3, lw=0.8, capsize=1.5, label=p if a == arms[0] else None)
                        ticks.append(y)
                        labels.append(a)
                    y += 1
                y += 0.5
            ax.set_yticks(ticks)
            ax.set_yticklabels(labels, fontsize=7)
            ax.set_xlabel("Macro-F1, DS-2 (95% patient-cluster CI)")
            ax.legend(frameon=False, fontsize=7, loc="lower right")
            ax.margins(0.04)
            save(fig, "fig_r2_e1_strict_vs_original", "r2_mitbih_sensitivity_summary.csv")
    df = read_table(T / "r2_incart_aggregation_paired.csv")
    if not df.empty and "difference" in df.columns:
        sel = df[df["difference"].notna()]
        if len(sel):
            fig, ax = plt.subplots(figsize=(3.5, 0.35 * len(sel) + 0.8))
            for i, r in enumerate(sel.itertuples()):
                ax.errorbar(r.difference, i, xerr=_err(r.difference, r.ci_low, r.ci_high),
                            fmt="o", color="black", ms=3, lw=0.8, capsize=1.5)
            ax.axvline(0, color="#6B6B6B", lw=0.6, ls="--")
            ax.set_yticks(range(len(sel)))
            ax.set_yticklabels([f"{r.a.split('|')[0]} {r.eval}" for r in sel.itertuples()], fontsize=7)
            ax.set_xlabel("Macro-F1 difference, DS-1+INCART minus DS-1 only")
            ax.margins(0.04)
            save(fig, "fig_r2_e2_incart_aggregation", "r2_incart_aggregation_paired.csv")
    df = read_table(T / "r2_shift_ladder_summary.csv")
    if not df.empty and "auroc" in df.columns:
        sel = df[df["detector"].isin(["mc_entropy", "knn"]) & df["auroc"].notna()]
        if "model_set" in sel.columns:
            pick = "R2_strict" if (sel["model_set"] == "R2_strict").any() else sel["model_set"].iloc[0] if len(sel) else None
            sel = sel[(sel["model_set"] == pick) | (sel["category"] == "familiar_vs_unseen_patient")]
        sel = sel[sel["arm"] == "A_wave"] if "arm" in sel.columns and (sel["arm"] == "A_wave").any() else sel
        if len(sel):
            cats = ["preprocessing_sensitivity", "heldout_cohort_heterogeneity",
                    "familiar_vs_unseen_patient", "cross_database"]
            sel = sel.assign(_c=sel["category"].map({c: i for i, c in enumerate(cats)})).sort_values(["_c", "comparison"])
            comps = list(dict.fromkeys(sel["comparison"]))
            fig, ax = plt.subplots(figsize=(7.2, 0.22 * len(comps) + 1.0))
            for j, det in enumerate(["mc_entropy", "knn"]):
                s = sel[sel["detector"] == det]
                for r in s.itertuples():
                    i = comps.index(r.comparison) + (j - 0.5) * 0.3
                    ax.errorbar(r.auroc, i, xerr=_err(r.auroc, r.ci_low, r.ci_high),
                                fmt="o" if det == "mc_entropy" else "s", ms=2.5, lw=0.7, capsize=1,
                                color="black" if det == "mc_entropy" else "#6B6B6B",
                                label=det if r.Index == s.index[0] else None)
            ax.axvline(0.5, color="#6B6B6B", lw=0.6, ls="--")
            ax.set_yticks(range(len(comps)))
            ax.set_yticklabels(comps, fontsize=6)
            ax.set_xlabel("Detection AUROC (seed mean, 95% patient-cluster CI)")
            ax.legend(frameon=False, fontsize=7, loc="lower right")
            ax.margins(0.04)
            save(fig, "fig_r2_e6_shift_ladder", "r2_shift_ladder_summary.csv")
    df = read_table(T / "r2_significant_improvements.csv")
    if not df.empty:
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        protos = list(dict.fromkeys(df["protocol"]))
        qs = list(dict.fromkeys(df["question"]))
        w = 0.8 / max(1, len(protos))
        greys = ["black", "#6B6B6B", "#A0A0A0", "#C8C8C8"]
        for k, p in enumerate(protos):
            s = df[df["protocol"] == p].set_index("question")
            ax.barh([i + k * w for i in range(len(qs))],
                    [s.loc[q, "n_significant_improvements"] if q in s.index else 0 for q in qs],
                    height=w, color=greys[k % 4], label=p, hatch=["", "//", "..", "xx"][k % 4],
                    edgecolor="black", lw=0.4)
        ax.set_yticks([i + w * (len(protos) - 1) / 2 for i in range(len(qs))])
        ax.set_yticklabels(qs, fontsize=6)
        ax.set_xlabel("Evaluation sets with a significant improvement (Holm)")
        ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        save(fig, "fig_r2_e7_significant_improvements", "r2_significant_improvements.csv")
    df = read_table(T / "r2_peak_matching_coverage.csv")
    if not df.empty and "sensitivity" in df.columns:
        s = df[df["sensitivity"].notna()]
        if len(s):
            fig, ax = plt.subplots(figsize=(3.5, 2.0))
            x = np.arange(len(s))
            ax.bar(x - 0.18, s["sensitivity"], 0.36, color="black", label="sensitivity")
            ax.bar(x + 0.18, s["ppv"], 0.36, color="white", edgecolor="black", hatch="//", label="PPV")
            ax.set_xticks(x)
            ax.set_xticklabels(s["database"])
            ax.set_ylim(min(0.8, float(np.nanmin(s[["sensitivity", "ppv"]].values)) - 0.02), 1.005)
            ax.set_ylabel("One-to-one matching (150 ms)")
            ax.legend(frameon=False, fontsize=7)
            save(fig, "fig_r2_e8_peak_matching", "r2_peak_matching_coverage.csv")
    atomic_write_json(F / "figure_sources.json", src)
    return src


# --------------------------------------------------------------------------- #
# reports
# --------------------------------------------------------------------------- #
def _status_of(status: Dict, exp: str) -> str:
    keys = [k for k in status if k == exp or k.startswith(exp)]
    return ", ".join(f"{k}: {status[k].get('status')}" for k in keys) or "NOT RUN"


def reviewer_coverage(out: Path, status: Dict, integrity: Dict, tests: Dict) -> str:
    T = out / "tables"
    lines = ["# R2 reviewer coverage", "",
             "Status distinguishes code availability (IMPLEMENTED), synthetic tests (TESTED_SYNTHETIC), "
             "execution on the real data (COMPLETED_REAL_DATA), passing the integrity audit (VALIDATED) "
             "and the reviewer's acceptance, which no file can show.", ""]
    ok_integrity = integrity.get("summary", {}).get("n_failed", None) == 0
    for c, (title, exps, files) in COMMENTS.items():
        st = [_status_of(status, e) for e in exps]
        real = all(any(status.get(k, {}).get("status") in ("COMPLETED_REAL_DATA", "VALIDATED",
                                                           "REQUIRES_MANUAL_REVIEW")
                       and status.get(k, {}).get("data") == "real" for k in status if k.startswith(e))
                   for e in exps)
        nonempty = [f for f in files if (T / f).exists() and not read_table(T / f).empty]
        cat = "IMPLEMENTED"
        if tests.get("passed"):
            cat = "TESTED_SYNTHETIC"
        if real and len(nonempty) == len(files):
            cat = "COMPLETED_REAL_DATA"
            if ok_integrity:
                cat = "VALIDATED"
        elif real:
            cat = "PARTIAL"
        if any("FAILED" in s for s in st):
            cat = "FAILED" if not real else "PARTIAL"
        lines += [f"## Comment {c}: {title}", "", f"- Category: **{cat}**",
                  f"- Experiments: {'; '.join(st)}",
                  f"- Output tables with rows: {len(nonempty)}/{len(files)} "
                  f"({', '.join(nonempty) or 'none'})",
                  "- Reviewer acceptance: REQUIRES_MANUAL_REVIEW (to be judged by the authors and reviewer)", ""]
    return "\n".join(lines) + "\n"


def final_report(out: Path, status: Dict) -> str:
    T = out / "tables"
    L = ["# Revision R2: results report", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from the tables in {T}. Every number "
         "below is read from those tables; 'NA' or NOT COMPUTED marks results that do not exist yet.", ""]
    e1 = read_table(T / "r2_mitbih_sensitivity_summary.csv")
    L += ["## 1. Strict MIT-BIH protocol (Reviewer 1, comment 1)", ""]
    if e1.empty:
        L.append(NC)
    else:
        for arm in sorted(set(e1["arm"].dropna())):
            parts = []
            for proto, ev in (("R1_original", "ds2"), ("R1_test_only_excl202", "ds2_strict"), ("R2_strict", "ds2_strict")):
                r = e1[(e1["protocol"] == proto) & (e1["eval"] == ev) & (e1["arm"] == arm)]
                if len(r):
                    parts.append(f"{proto} {ci(r.iloc[0])}")
            if parts:
                L.append(f"- {arm}: " + "; ".join(parts))
        p = read_table(T / "r2_mitbih_sensitivity_paired.csv")
        if not p.empty and "difference" in p.columns:
            L += ["", "Paired on identical evaluation patients (R2 strict model minus R1 model):", ""]
            for r in p[p["difference"].notna()].itertuples():
                L.append(f"- {r.eval} {r.arm}: {fmt(r.difference)} [{fmt(r.ci_low)}, {fmt(r.ci_high)}], "
                         f"p = {fmt(r.p_value, 4)}, Holm p = {fmt(getattr(r, 'p_holm', float('nan')), 4)}")
    e2 = read_table(T / "r2_incart_aggregation_paired.csv")
    L += ["", "## 2. Patient-disjoint INCART aggregation (comment 1)", ""]
    if e2.empty or "difference" not in e2.columns:
        L.append(NC)
    else:
        for r in e2[e2["difference"].notna()].itertuples():
            L.append(f"- {r.question} on {r.eval}: {fmt(r.difference)} [{fmt(r.ci_low)}, {fmt(r.ci_high)}], "
                     f"Holm p = {fmt(r.p_holm, 4)} ({r.n_clusters} patient clusters)")
    e3 = read_table(T / "r2_nested_cv_summary.csv")
    L += ["", "## 3. Nested cross-validation (comment 2; EXPLORATORY)", ""]
    if e3.empty:
        L.append("NOT COMPUTED (extended mode). The reviewer's alternative applies: context-model "
                 "findings are presented as exploratory.")
    else:
        pooled = e3[(e3.get("level") == "pooled")] if "level" in e3.columns else e3
        for r in pooled.itertuples():
            L.append(f"- {r.arm}: pooled out-of-fold macro-F1 {fmt(r.macro_f1)} "
                     f"[{fmt(r.macro_f1_ci_low)}, {fmt(r.macro_f1_ci_high)}]")
    e4 = read_table(T / "r2_patient_shift_summary.csv")
    L += ["", "## 4. Familiar vs unseen patients (comment 3)", ""]
    if e4.empty:
        L.append("NOT COMPUTED (extended mode). Until then the DS-2 halves comparison is reported only "
                 "as held-out cohort heterogeneity.")
    else:
        s = e4[e4["detector"].isin(["mc_entropy", "knn", "msp"])]
        for r in s.itertuples():
            L.append(f"- split {r.split}, {r.analysis}, {r.arm}, {r.detector}: AUROC {fmt(r.auroc)} "
                     f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}]")
    e7 = read_table(T / "r2_significant_improvements.csv")
    L += ["", "## 5. RR and context comparisons (comment 5)", ""]
    if e7.empty:
        L.append(NC)
    else:
        for r in e7.itertuples():
            L.append(f"- [{r.protocol}] {r.statement}")
    e6 = read_table(T / "r2_shift_ladder_summary.csv")
    L += ["", "## 6. Shift ladder (comments 4-5)", ""]
    if e6.empty:
        L.append(NC)
    else:
        s = e6[(e6["detector"] == "mc_entropy")]
        for r in s.itertuples():
            L.append(f"- {r.category} | {r.comparison} | {r.model_set} {r.arm}: AUROC {fmt(r.auroc)} "
                     f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}]")
    e8 = read_table(T / "r2_peak_matching_coverage.csv")
    L += ["", "## 7. R-peak matching (comment 6)", ""]
    if e8.empty:
        L.append(NC)
    else:
        for r in e8.itertuples():
            if hasattr(r, "sensitivity") and pd.notna(getattr(r, "sensitivity", np.nan)):
                L.append(f"- {r.database}: sensitivity {fmt(r.sensitivity, 4)}, PPV {fmt(r.ppv, 4)}, "
                         f"R1-rule reused annotations {int(getattr(r, 'r1_rule_reused_annotations', 0) or 0)}")
    mc = read_table(T / "r2_matched_classification.csv")
    if not mc.empty and "condition" in mc.columns:
        L += ["", "Matched-beat classification (common beats; not end-to-end):", ""]
        for r in mc[mc["condition"].notna()].itertuples():
            L.append(f"- {r.eval} {r.arm} {r.condition}: macro-F1 {fmt(r.macro_f1)} "
                     f"[{fmt(r.macro_f1_ci_low)}, {fmt(r.macro_f1_ci_high)}] on {int(r.n_common_beats)} beats")
    L += ["", "## Suggested manuscript text (to be checked by the authors)", "",
          "Methods (statistics). Confidence intervals were obtained with a patient-cluster bootstrap "
          "(MIT-BIH records 201 and 202 treated as one patient; INCART patients from the database headers; "
          "SVDB records, as no patient identifiers are published). For results averaged over training "
          "seeds, each replicate resampled patients once, recomputed the metric for every seed and "
          "averaged them; the interval is the 2.5th-97.5th percentile of these replicate means "
          "(conditional on the observed seeds); a hierarchical variant also resampled seeds. Paired "
          "comparisons resampled the same patients for both models, and two-sided p-values from the "
          "bootstrap null-shift test were Holm-corrected within each evaluation set.", "",
          "Results and limitations must be written from the numbers above. Unsupported claims to remove:", ""]
    L += [f"- {c}" for c in UNSUPPORTED_CLAIMS]
    L += ["", "## Experiment status", "", "```", json.dumps({k: v.get("status") for k, v in status.items()},
                                                          indent=1), "```"]
    return "\n".join(L) + "\n"


LIMITATIONS = """# R2 limitations (scientific)

1. Records 201 and 202 are the only same-subject pair documented for MIT-BIH; no other identity is
   inferred. SVDB publishes no patient identifiers, so its records are the resampling unit (an
   unknown number of subjects may contribute several records). PTB-XL uses patient_id only when
   ptbxl_database.csv is available; otherwise records.
2. The context models were designed after an earlier DS-2 error analysis. Strict protocols and
   nested CV do not remove that history: context findings remain EXPLORATORY, and DS-2 cannot be
   described as untouched by model development.
3. Familiar-versus-unseen (R2-E4) compares later segments of training patients with the same
   segments of other patients. Residual confounders: rhythm content changing within a recording,
   recording-session effects, clinical composition of DS-1 vs DS-2 (split A), class composition
   (addressed only by the normal-beat analysis), and finite numbers of patients. It is not pure
   identity detection and does not isolate a causal patient effect.
4. The primary intervals condition on the observed training seeds; hierarchical intervals are
   reported as a sensitivity analysis. Bootstrap intervals with 13-22 patient clusters are
   approximate; percentile intervals can be anti-conservative with few clusters.
5. The bootstrap null-shift test assumes the shape of the bootstrap distribution approximates
   the null distribution of the statistic; with few clusters p-values are approximate.
6. Matched-beat classification (R2-E8) uses beats that the detector found; it is not end-to-end
   performance. Detection coverage is reported separately.
7. Preprocessing variants change one step at a time, for two model arms and the tested detectors;
   no conclusion extends to other pipelines, models or detectors, and AUROCs of different
   comparisons are not subtracted.
8. Non-significant differences are not evidence of equivalence; no equivalence margin was
   pre-specified, so none is tested.
9. Hyper-parameters of the main models are R1's (selected on DS-1 validation in earlier rounds,
   a set that contained record 201); the strict test set excludes 202, so this does not leak
   into strict test results, but it is disclosed.
10. Resumed training does not restore the data-loader random state; a run interrupted and resumed
    can differ slightly from an uninterrupted one (the run's metadata records resumptions).
"""


def runtime_report(out: Path, status: Dict, estimate: Optional[Dict]) -> Dict:
    return {"estimate": estimate or {}, "actual_minutes": {k: v.get("minutes") for k, v in status.items()},
            "generated": time.strftime("%Y-%m-%d %H:%M:%S")}


def manuscript_map_rows() -> List[Dict]:
    return [{"manuscript_location": a, "r2_experiments": b, "r2_sources": c, "required_change": d,
             "status": "update after the real run; numbers from the listed tables"} for a, b, c, d in MANUSCRIPT_MAP] + \
        [{"manuscript_location": "Unsupported claim to remove", "r2_experiments": "", "r2_sources": "",
          "required_change": c, "status": "remove or qualify"} for c in UNSUPPORTED_CLAIMS]


def write_all(out: Path, status: Dict, statistical_methods_md: str, estimate: Optional[Dict] = None,
              tests: Optional[Dict] = None) -> Dict:
    T = out / "tables"
    T.mkdir(parents=True, exist_ok=True)
    integ = json.loads((T / "r2_integrity_checks.json").read_text()) if (T / "r2_integrity_checks.json").exists() else {}
    made = {"latex": latex_tables(out)}
    try:
        made["figures"] = list(figures(out))
    except Exception as exc:  # noqa: BLE001
        import traceback
        made["figures_error"] = repr(exc)
        print("figure generation failed:\n" + traceback.format_exc(), flush=True)
    atomic_write_text(T / "r2_statistical_methods.md", statistical_methods_md)
    atomic_write_text(T / "r2_limitations.md", LIMITATIONS)
    atomic_write_text(T / "r2_reviewer_coverage.md", reviewer_coverage(out, status, integ, tests or {}))
    atomic_write_text(T / "r2_final_results_report.md", final_report(out, status))
    write_table(T / "r2_manuscript_update_map.csv", manuscript_map_rows())
    atomic_write_json(T / "r2_experiment_status.json", status)
    atomic_write_json(T / "r2_runtime_report.json", runtime_report(out, status, estimate))
    return made
