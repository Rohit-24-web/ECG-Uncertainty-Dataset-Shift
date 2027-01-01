"""Publication tables 1-7. Every value is read from saved experiment artifacts.

Each builder returns a pandas DataFrame and writes CSV + LaTeX to results/tables/.
If an input is missing the cell is written as 'n/a' - never as an invented number.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _fmt(mean: Optional[float], std: Optional[float] = None, nd: int = 4) -> str:
    if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
        return "n/a"
    if std is None or not np.isfinite(std):
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f} ± {std:.{nd}f}"


def _emit(df: pd.DataFrame, io, name: str, caption: str) -> pd.DataFrame:
    io.save_csv(df, "tables", f"{name}.csv")
    latex = df.to_latex(index=False, escape=True, caption=caption,
                        label=f"tab:{name}", column_format="l" + "r" * (df.shape[1] - 1))
    with open(io.path("tables", f"{name}.tex"), "w") as f:
        f.write(latex)
    return df


# --------------------------------------------------------------------------- #
def table1_datasets(discovery: Dict, data_summary: Dict, ood_summary: Optional[Dict],
                    cfg, io) -> pd.DataFrame:
    rep = cfg.representation
    # If PTB-XL never loaded, the external column must read n/a throughout.
    # Printing lead counts and sampling rates for a dataset that was not opened
    # is fabrication, however plausible the values are.
    have_ood = bool(ood_summary) and bool(discovery.get("ptbxl"))
    pv = discovery.get("ptbxl", {}) if have_ood else {}

    def ext(value: str) -> str:
        return value if have_ood else "n/a (not loaded)"

    rows = [
        {"property": "Source", "MIT-BIH (ID)": "Kaggle mirror (Kachuee et al.)",
         "PTB-XL (external)": ext(f"PTB-XL waveforms ({pv.get('format', 'unknown')})")},
        {"property": "Role", "MIT-BIH (ID)": "train / val / test",
         "PTB-XL (external)": ext("external-domain evaluation")},
        {"property": "Beat-level labels", "MIT-BIH (ID)": "yes (AAMI EC57, 5 classes)",
         "PTB-XL (external)": ext("NO - record-level diagnoses only")},
        {"property": "Native sampling rate", "MIT-BIH (ID)": "125 Hz (mirror)",
         "PTB-XL (external)": ext(f"{pv.get('sampling_rates_observed', '?')} Hz")},
        {"property": "Leads", "MIT-BIH (ID)": "1 (MLII-derived)",
         "PTB-XL (external)": ext(
             f"{pv.get('n_leads_observed', ['?'])[0]} (lead {rep.ptbxl_lead} used)")},
        {"property": "Input representation",
         "MIT-BIH (ID)": f"{rep.input_length} samples @ {rep.sampling_rate} Hz",
         "PTB-XL (external)": ext(
             f"{rep.input_length} samples @ {rep.sampling_rate} Hz (resampled)")},
        {"property": "Train beats",
         "MIT-BIH (ID)": data_summary["shapes"]["train"][0], "PTB-XL (external)": "-"},
        {"property": "Validation beats",
         "MIT-BIH (ID)": data_summary["shapes"]["val"][0], "PTB-XL (external)": "-"},
        {"property": "Test beats",
         "MIT-BIH (ID)": data_summary["shapes"]["test"][0],
         "PTB-XL (external)": (ood_summary or {}).get("n_beats", "n/a")},
        {"property": "Records used", "MIT-BIH (ID)": "n/a (pre-segmented mirror)",
         "PTB-XL (external)": (ood_summary or {}).get("n_records_used", "n/a")},
        {"property": "Patient identifiers",
         "MIT-BIH (ID)": "absent - split is INTRA-patient",
         "PTB-XL (external)": ext("not required (unlabeled use)")},
    ]
    return _emit(pd.DataFrame(rows), io, "table1_datasets",
                 "Dataset characteristics and common input representation.")


def table2_model_comparison(agg: Dict[str, Dict], io,
                            metrics: Optional[List[str]] = None) -> pd.DataFrame:
    # macro_f1/accuracy are single-pass softmax; *_mc are MC-Dropout averaged.
    # Both are shown because the rejection analysis operates on the MC
    # predictions, so quoting only the single-pass numbers alongside a selective
    # accuracy derived from MC would be internally inconsistent.
    metrics = metrics or ["macro_f1", "macro_f1_mc", "balanced_accuracy",
                          "accuracy", "accuracy_mc", "mc_accuracy_gain",
                          "weighted_f1", "cohen_kappa"]
    rows = []
    for model, m in agg.items():
        row = {"Model": model,
               "Seeds": m.get(metrics[0], {}).get("n", 0)}
        for k in metrics:
            e = m.get(k)
            row[k] = _fmt(e["mean"], e["std"]) if e else "n/a"
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    return _emit(df, io, "table2_model_comparison",
                 "Main model comparison on the MIT-BIH held-out test set "
                 "(mean ± SD over matched seeds). Columns without the _mc suffix "
                 "use single-pass softmax; _mc columns use MC-Dropout averaging.")


def table3_per_class(result: Dict, class_names: List[str], io,
                     model_label: str = "") -> pd.DataFrame:
    pc = result["test_metrics"]["per_class"]
    rows = [{"Class": c, "Precision": round(pc[c]["precision"], 4),
             "Recall (sensitivity)": round(pc[c]["recall"], 4),
             "F1": round(pc[c]["f1"], 4), "Support": pc[c]["support"]}
            for c in class_names]
    rows.append({"Class": "Macro avg",
                 "Precision": round(np.mean([pc[c]["precision"] for c in class_names]), 4),
                 "Recall (sensitivity)": round(np.mean([pc[c]["recall"] for c in class_names]), 4),
                 "F1": round(result["test_metrics"]["macro_f1"], 4),
                 "Support": sum(pc[c]["support"] for c in class_names)})
    return _emit(pd.DataFrame(rows), io, "table3_per_class",
                 f"Per-class performance{(' - ' + model_label) if model_label else ''}.")


def table4_ablation(agg: Dict[str, Dict], io) -> pd.DataFrame:
    order = ["A_cnn", "B_cnn_attn", "C_cnn_attn_drop_nomc",
             "D_cnn_attn_mcdropout", "E_full_with_rejection"]
    label = {
        "A_cnn": "A: CNN",
        "B_cnn_attn": "B: CNN + attention",
        "C_cnn_attn_drop_nomc": "C: + dropout (single-pass)",
        "D_cnn_attn_mcdropout": "D: + MC-Dropout",
        "E_full_with_rejection": "E: + uncertainty rejection",
    }
    cols = ["macro_f1", "balanced_accuracy", "ece", "brier",
            "coverage", "selective_accuracy", "aurc", "ood_auroc"]
    rows = []
    for v in order:
        if v not in agg:
            continue
        row = {"Variant": label[v], "Seeds": agg[v].get("macro_f1", {}).get("n", 0)}
        for c in cols:
            e = agg[v].get(c)
            row[c] = _fmt(e["mean"], e["std"]) if e else "n/a"
        rows.append(row)
    return _emit(pd.DataFrame(rows), io, "table4_ablation",
                 "Ablation study. Variants A-D are evaluated at full coverage; "
                 "variant E adds the frozen rejection stage, so its contribution "
                 "appears in the selective columns.")


def table5_calibration(agg: Dict[str, Dict], io,
                       temp_scaled: Optional[Dict[str, Dict]] = None) -> pd.DataFrame:
    rows = []
    for model, m in agg.items():
        row = {"Model": model}
        for k, lbl in [("ece", "ECE"), ("brier", "Brier"), ("nll", "NLL")]:
            e = m.get(k)
            row[lbl] = _fmt(e["mean"], e["std"]) if e else "n/a"
        if temp_scaled and model in temp_scaled:
            t = temp_scaled[model]
            row["ECE (temp-scaled)"] = _fmt(t.get("ece_mean"), t.get("ece_std"))
            row["Temperature"] = _fmt(t.get("temperature_mean"), t.get("temperature_std"), 3)
        rows.append(row)
    return _emit(pd.DataFrame(rows), io, "table5_calibration",
                 "Calibration on the MIT-BIH test set. Temperature was fitted on "
                 "the validation split only.")


def table6_ood(agg: Dict[str, Dict], io) -> pd.DataFrame:
    rows = []
    for model, m in agg.items():
        row = {"Model": model}
        for k, lbl in [("ood_auroc", "AUROC"), ("ood_auprc", "AUPRC"),
                       ("ood_fpr95", "FPR@95TPR")]:
            e = m.get(k)
            row[lbl] = _fmt(e["mean"], e["std"]) if e else "n/a"
        rows.append(row)
    df = pd.DataFrame(rows)
    return _emit(df, io, "table6_ood",
                 "Detection of PTB-XL (external domain) from MIT-BIH test beats "
                 "using the primary uncertainty score. AUROC = 0.5 is chance; "
                 "values at or below 0.5 indicate the score does not flag this "
                 "particular domain shift.")


def table7_rejection(agg: Dict[str, Dict], io,
                     coverage_tables: Optional[Dict[str, Dict]] = None) -> pd.DataFrame:
    rows = []
    for model, m in agg.items():
        row = {"Model": model}
        for k, lbl in [("accuracy", "Accuracy @ 100% cov"),
                       ("acc_at_cov90", "Acc @ 90% cov"),
                       ("acc_at_cov80", "Acc @ 80% cov"),
                       ("acc_at_cov50", "Acc @ 50% cov"),
                       ("aurc", "AURC"),
                       ("coverage", "Op. coverage"),
                       ("selective_accuracy", "Op. selective acc"),
                       ("accuracy_gain_from_rejection", "Op. gain")]:
            e = m.get(k)
            row[lbl] = _fmt(e["mean"], e["std"]) if e else "n/a"
        if coverage_tables and model in coverage_tables:
            for lvl, val in coverage_tables[model].items():
                row[lvl] = _fmt(val.get("mean"), val.get("std"))
        rows.append(row)
    return _emit(pd.DataFrame(rows), io, "table7_rejection",
                 "Uncertainty-aware rejection. Fixed-coverage accuracy and AURC are "
                 "the cross-model comparison. 'Op.' columns use the operating point "
                 "selected on validation to meet the target selective risk and then "
                 "frozen; a model whose error is already below that target rejects "
                 "almost nothing, so operating-point coverage is not comparable "
                 "across models.")


def build_all_tables(discovery, data_summary, ood_summary, cfg, io,
                     agg_models, agg_ablation, best_result,
                     coverage_tables=None, temp_scaled=None) -> Dict[str, pd.DataFrame]:
    names = list(cfg.data.class_names)
    return {
        "table1": table1_datasets(discovery, data_summary, ood_summary, cfg, io),
        "table2": table2_model_comparison(agg_models, io),
        "table3": table3_per_class(best_result, names, io, best_result["model"]),
        "table4": table4_ablation(agg_ablation, io),
        "table5": table5_calibration(agg_models, io, temp_scaled),
        "table6": table6_ood(agg_models, io),
        "table7": table7_rejection(agg_models, io, coverage_tables),
    }


def table8_class_matched_ood(sweep: Dict, io) -> pd.DataFrame:
    """Uncorrected vs class-matched OOD AUROC per architecture."""
    rows = []
    for model, e in sweep["per_model"].items():
        cmp_ = e.get("matched_vs_uncorrected", {})
        rows.append({
            "Model": model,
            "Seeds": e["n_seeds"],
            "AUROC (all beats)": _fmt(e["auroc_uncorrected"]["mean"],
                                      e["auroc_uncorrected"]["std"]),
            "AUROC (normal only)": _fmt(e["auroc_class_matched"]["mean"],
                                        e["auroc_class_matched"]["std"]),
            "Shift": _fmt(e["auroc_shift"]["mean"], e["auroc_shift"]["std"]),
            "p (paired)": (f"{cmp_['preferred_p']:.2g}" if cmp_ else "n/a"),
            "Seeds < 0.5 (matched)": f"{e['n_seeds_matched_below_chance']}/{e['n_seeds']}",
            "ID-N entropy": _fmt(e["id_normal_entropy"]["mean"],
                                 e["id_normal_entropy"]["std"]),
            "Ext-N entropy": _fmt(e["ext_normal_entropy"]["mean"],
                                  e["ext_normal_entropy"]["std"]),
        })
    return _emit(pd.DataFrame(rows), io, "table8_class_matched_ood",
                 "OOD detection by predictive entropy before and after class "
                 "matching. 'Normal only' compares MIT-BIH test beats labelled N "
                 "against PTB-XL beats from records whose sole diagnostic statement "
                 "is sinus rhythm. AUROC below 0.5 indicates lower entropy on "
                 "external data.")


def table9_imbalance_calibration(imb_selection: Dict, io) -> pd.DataFrame:
    """Calibration under each imbalance strategy, from the selection arm.

    All four arms share the seed, architecture and epoch budget, so differences
    in fitted temperature and ECE are attributable to the imbalance strategy.
    Temperature > 1 means over-confident, < 1 under-confident.
    """
    rows = []
    for cand in imb_selection["candidates"]:
        r = io.load_json("logs", f"{cand['experiment_id']}_result.json") or {}
        cal = r.get("calibration_raw") or {}
        cal_t = r.get("calibration_temperature_scaled") or {}
        temp = (r.get("temperature") or {}).get("temperature")
        label = cand["imbalance"] + (f" (p={cand['class_weight_power']})"
                                     if cand["imbalance"] == "class_weight" else "")
        rows.append({
            "Strategy": label,
            "Val macro-F1": _fmt(cand.get("val_macro_f1")),
            "Test macro-F1": _fmt((r.get("test_metrics") or {}).get("macro_f1")),
            "Mean conf.": _fmt(cal.get("mean_confidence")),
            "Accuracy": _fmt(cal.get("accuracy")),
            "Conf. - acc.": _fmt(cal.get("overconfidence_gap")),
            "ECE": _fmt(cal.get("ece")),
            "Temperature": _fmt(temp, nd=3),
            "ECE (temp.)": _fmt(cal_t.get("ece")),
        })
    return _emit(pd.DataFrame(rows), io, "table9_imbalance_calibration",
                 "Effect of the class-imbalance strategy on calibration (same seed, "
                 "architecture and epoch budget). Temperature fitted on validation; "
                 "T < 1 indicates under-confidence, T > 1 over-confidence.")
