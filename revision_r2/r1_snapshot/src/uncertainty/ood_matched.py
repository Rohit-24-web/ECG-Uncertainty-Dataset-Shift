"""Class-matched OOD analysis.

WHY THIS EXISTS

The headline cross-dataset comparison pits ALL MIT-BIH test beats against a
random sample of PTB-XL beats. Those two sets differ in two ways at once:

  1. Domain      - different population, hardware, lead set, sampling rate.
  2. Class mix   - MIT-BIH test is ~17% pathological (S/V/F/Q). A random PTB-XL
                   record sample is dominated by sinus rhythm.

A classifier is uncertain on pathological beats and confident on normal ones, so
the class-mix difference alone pushes mean PTB-XL uncertainty DOWN. If the
uncorrected AUROC lands below 0.5, the honest question is whether that reflects
"uncertainty does not detect this shift" or merely "the external sample was
easier". The two are not distinguishable from the uncorrected number.

`class_matched_ood_report` removes confound 2 by comparing only class-N beats on
both sides: MIT-BIH test beats labelled N, against PTB-XL beats from records
whose sole diagnostic statement is normal sinus rhythm. Whatever separation
survives is attributable to domain, not to class composition.

`stratified_ood_report` additionally reports per-predicted-class uncertainty on
both sides, so a reviewer can see the composition effect directly.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .ood import ood_detection_report, uncertainty_histograms


def class_matched_ood_report(id_scores: np.ndarray, id_labels: np.ndarray,
                             ood_scores_normal: np.ndarray,
                             normal_class_index: int = 0,
                             score_name: str = "predictive_entropy") -> Dict:
    """Compare uncertainty on class-N beats only, both sides.

    id_scores / id_labels : uncertainty and TRUE labels on the ID test set.
    ood_scores_normal     : uncertainty on external beats drawn from
                            normal-only records (see load_ptbxl_norm_probe).
    """
    id_scores = np.asarray(id_scores, dtype=np.float64)
    id_labels = np.asarray(id_labels)
    mask = id_labels == normal_class_index
    if mask.sum() == 0:
        raise ValueError(f"No ID beats with label {normal_class_index}")

    id_n = id_scores[mask]
    rep = ood_detection_report(id_n, np.asarray(ood_scores_normal, dtype=np.float64),
                               score_name)
    rep.update({
        "comparison": "class_matched_normal_only",
        "n_id_normal": int(mask.sum()),
        "n_id_total": int(len(id_scores)),
        "id_normal_fraction": float(mask.mean()),
        "interpretation_note": (
            "Both sides contain only normal beats, so class composition is held "
            "fixed and any remaining separation is attributable to domain shift "
            "(population, hardware, lead, sampling rate) rather than to one set "
            "being pathologically harder than the other. Compare this AUROC "
            "against the uncorrected one: a large difference means the "
            "uncorrected number was driven by class mix, not by domain."),
    })
    return rep


def composition_effect(id_scores: np.ndarray, id_labels: np.ndarray,
                       class_names: list, normal_class_index: int = 0) -> Dict:
    """Mean uncertainty per TRUE class on the ID set.

    Quantifies how much of any ID/OOD uncertainty gap the class mix can explain:
    if pathological beats carry far more uncertainty than normal ones, then an
    external set with fewer pathological beats will show lower mean uncertainty
    for reasons that have nothing to do with domain shift.
    """
    id_scores = np.asarray(id_scores, dtype=np.float64)
    id_labels = np.asarray(id_labels)
    per_class = {}
    for c, name in enumerate(class_names):
        m = id_labels == c
        if m.sum() == 0:
            continue
        per_class[name] = {"n": int(m.sum()), "mean": float(id_scores[m].mean()),
                           "std": float(id_scores[m].std(ddof=1)) if m.sum() > 1 else 0.0,
                           "median": float(np.median(id_scores[m]))}
    norm_name = class_names[normal_class_index]
    normal_mean = per_class[norm_name]["mean"]
    path_mask = id_labels != normal_class_index
    path_mean = float(id_scores[path_mask].mean()) if path_mask.sum() else float("nan")

    return {
        "per_true_class_uncertainty": per_class,
        "normal_mean": normal_mean,
        "pathological_mean": path_mean,
        "pathological_minus_normal": path_mean - normal_mean,
        "id_pathological_fraction": float(path_mask.mean()),
        "note": ("If pathological_minus_normal is large and positive, an external "
                 "set with a lower pathological fraction will show lower mean "
                 "uncertainty purely from composition. Report this next to any "
                 "sub-chance OOD AUROC."),
    }


def predicted_class_distribution(predictions: np.ndarray, class_names: list) -> Dict:
    n = max(len(predictions), 1)
    return {class_names[c]: {"n": int((predictions == c).sum()),
                             "fraction": float((predictions == c).mean())}
            for c in range(len(class_names))}


def run_matched_ood_analysis(experiment_id: str, data, X_ood: np.ndarray, cfg, io,
                             device, discovery: Optional[Dict] = None,
                             X_normal: Optional[np.ndarray] = None,
                             max_normal_records: int = 300,
                             verbose: bool = True) -> Dict:
    """Self-contained class-matched OOD analysis.

    Rebuilds the model from its saved checkpoint rather than relying on a
    variable left over from an earlier cell, so this can be run on its own in a
    fresh session as long as the experiment's checkpoint and result JSON exist.

    Needs only: an experiment_id, the ECGData object, the OOD beats, cfg, io and
    a device. `X_normal` (normal-only external beats) is loaded automatically
    from `discovery` when not supplied.
    """
    import torch

    from ..models.architectures import build_model
    from .mc_dropout import mc_dropout_predict

    result = io.load_json("logs", f"{experiment_id}_result.json")
    if result is None:
        raise FileNotFoundError(
            f"No result JSON for experiment_id {experiment_id!r} under "
            f"{io.path('logs', '')}. Train the model first (notebook section 12).")

    ckpt = io.checkpoint_path(experiment_id).with_suffix(".best.pt")
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    overrides: Dict = {}
    variant = result.get("variant")
    if variant:
        from experiments.run_experiment import ABLATION_VARIANTS
        v = ABLATION_VARIANTS.get(variant, {})
        if "use_attention" in v:
            overrides["use_attention"] = v["use_attention"]
        if v.get("dropout") is not None:
            overrides["dropout"] = v["dropout"]

    model = build_model(result["model"], cfg, **overrides).to(device)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck.get("model_state", ck))
    model.eval()

    # Normal-only external beats: load them if the caller did not supply them.
    if X_normal is None and discovery is not None and discovery.get("ptbxl_available"):
        from ..data.ptbxl import load_ptbxl_norm_probe
        X_normal, _y_norm, prov = load_ptbxl_norm_probe(
            discovery["ptbxl_paths"], discovery["ptbxl"], cfg,
            max_records=max_normal_records)
        if verbose:
            print(f"normal-only external beats: {X_normal.shape[0]} "
                  f"from {prov['n_records_used']} records")

    names = list(cfg.data.class_names)
    mc = int(result.get("mc_samples", cfg.uncertainty.mc_samples)) or 1
    bs = cfg.training.eval_batch_size
    score_name = result.get("uncertainty_score", cfg.uncertainty.primary_score)

    unc_id = mc_dropout_predict(model, data.X_test, device, mc, bs)
    unc_ood = mc_dropout_predict(model, X_ood, device, mc, bs)
    unc_norm = (mc_dropout_predict(model, X_normal, device, mc, bs)
                if X_normal is not None else None)

    report = full_ood_analysis(unc_id, data.y_test, unc_ood, unc_norm, names,
                               score_name=score_name)
    report["experiment_id"] = experiment_id
    report["model"] = result["model"]
    report["mc_samples"] = mc
    io.save_json(report, "statistics", f"{experiment_id}_ood_matched.json")

    if verbose:
        u = report["uncorrected"]
        print(f"\nuncorrected AUROC     {u['auroc']:.4f}   "
              f"(ID {u['id_mean']:.4f} vs external {u['ood_mean']:.4f})")
        if "class_matched" in report:
            cm = report["class_matched"]
            print(f"class-matched AUROC   {cm['auroc']:.4f}   "
                  f"(normal beats only, n_id={cm['n_id_normal']}, n_ext={cm['n_ood']})")
            print(f"shift from matching   {report['auroc_shift_from_matching']:+.4f}")
        c = report["composition"]
        print(f"\nID uncertainty by true class:")
        for k, v in c["per_true_class_uncertainty"].items():
            print(f"  {k}: {v['mean']:.4f}  (n={v['n']})")
        print(f"normal {c['normal_mean']:.4f} vs pathological {c['pathological_mean']:.4f} "
              f"(gap {c['pathological_minus_normal']:+.4f}); "
              f"ID pathological fraction {c['id_pathological_fraction']:.3f}")
        print("\npredicted class distribution on external data:")
        for k, v in report["ood_predicted_class_distribution"].items():
            print(f"  {k}: {v['n']:>6}  ({v['fraction']:.3f})")
    return report


def full_ood_analysis(unc_id: Dict, y_id: np.ndarray, unc_ood: Dict,
                      unc_ood_normal: Optional[Dict], class_names: list,
                      score_name: str = "predictive_entropy",
                      normal_class_index: int = 0) -> Dict:
    """Uncorrected + class-matched + composition diagnostics in one object."""
    id_s = np.asarray(unc_id[score_name], dtype=np.float64)
    ood_s = np.asarray(unc_ood[score_name], dtype=np.float64)

    out = {
        "uncorrected": ood_detection_report(id_s, ood_s, score_name),
        "histograms": uncertainty_histograms(id_s, ood_s),
        "composition": composition_effect(id_s, y_id, class_names, normal_class_index),
        "ood_predicted_class_distribution": predicted_class_distribution(
            np.asarray(unc_ood["predictions"]), class_names),
        "id_predicted_class_distribution": predicted_class_distribution(
            np.asarray(unc_id["predictions"]), class_names),
    }
    if unc_ood_normal is not None:
        out["class_matched"] = class_matched_ood_report(
            id_s, y_id, np.asarray(unc_ood_normal[score_name], dtype=np.float64),
            normal_class_index, score_name)
        out["auroc_shift_from_matching"] = (
            out["class_matched"]["auroc"] - out["uncorrected"]["auroc"])
    return out


# --------------------------------------------------------------------------- #
# Sweep across every trained model and seed
# --------------------------------------------------------------------------- #
def run_matched_ood_sweep(rows, data, X_ood: np.ndarray, X_normal: np.ndarray,
                          cfg, io, device, verbose: bool = True) -> Dict:
    """Uncorrected and class-matched OOD AUROC for every neural model x seed.

    `rows` are the flattened multi-seed results (run_multiseed output). Ablation
    variants and the SVM are skipped: the SVM has no network checkpoint, and the
    ablation arms are architectural probes rather than the model comparison.

    The paired test asks whether class matching moves AUROC systematically for a
    given architecture - i.e. whether the uncorrected number was confounded by
    class composition for that model.
    """
    import pandas as pd

    from ..statistics.tests import paired_comparison

    if X_normal is None or len(X_normal) == 0:
        raise ValueError("X_normal (normal-only external beats) is required.")

    per_run = []
    for r in rows:
        if r.get("variant") or r["model"] == "SVM":
            continue
        rep = run_matched_ood_analysis(r["experiment_id"], data, X_ood, cfg, io, device,
                                       X_normal=X_normal, verbose=False)
        per_run.append({
            "model": r["model"], "seed": r["seed"], "experiment_id": r["experiment_id"],
            "auroc_uncorrected": rep["uncorrected"]["auroc"],
            "auroc_class_matched": rep["class_matched"]["auroc"],
            "auroc_shift": rep["auroc_shift_from_matching"],
            "id_normal_entropy": rep["class_matched"]["id_mean"],
            "ext_normal_entropy": rep["class_matched"]["ood_mean"],
            "id_normal_median": rep["class_matched"]["id_median"],
            "ext_normal_median": rep["class_matched"]["ood_median"],
            "pathological_minus_normal": rep["composition"]["pathological_minus_normal"],
            "ext_pred_N_fraction": rep["ood_predicted_class_distribution"]["N"]["fraction"]
            if "N" in rep["ood_predicted_class_distribution"] else None,
        })
        if verbose:
            print(f"  {r['experiment_id']:<28} uncorrected {per_run[-1]['auroc_uncorrected']:.4f}"
                  f"  matched {per_run[-1]['auroc_class_matched']:.4f}"
                  f"  shift {per_run[-1]['auroc_shift']:+.4f}")

    df = pd.DataFrame(per_run)
    io.save_csv(df, "tables", "ood_matched_per_run.csv")

    summary = {}
    for model, g in df.groupby("model"):
        g = g.sort_values("seed")
        entry = {"n_seeds": int(len(g))}
        for col in ["auroc_uncorrected", "auroc_class_matched", "auroc_shift",
                    "id_normal_entropy", "ext_normal_entropy",
                    "pathological_minus_normal", "ext_pred_N_fraction"]:
            v = g[col].astype(float).values
            entry[col] = {"mean": float(v.mean()),
                          "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        if len(g) >= 2:
            entry["matched_vs_uncorrected"] = paired_comparison(
                g["auroc_class_matched"].values, g["auroc_uncorrected"].values,
                "class_matched", "uncorrected")
        n_below = int((g["auroc_class_matched"] < 0.5).sum())
        entry["n_seeds_matched_below_chance"] = n_below
        summary[str(model)] = entry

    out = {"per_model": summary, "n_runs": len(per_run),
           "note": ("AUROC < 0.5 means entropy is LOWER on external data than on "
                    "in-distribution data. Class-matched compares normal beats only "
                    "on both sides, removing the class-composition confound.")}
    io.save_json(out, "statistics", "ood_matched_sweep.json")

    if verbose:
        print("\nper-model summary (mean ± SD over seeds):")
        for m, e in summary.items():
            u, c, s = e["auroc_uncorrected"], e["auroc_class_matched"], e["auroc_shift"]
            p = e.get("matched_vs_uncorrected", {}).get("preferred_p")
            print(f"  {m:<11} uncorrected {u['mean']:.4f}±{u['std']:.4f}  "
                  f"matched {c['mean']:.4f}±{c['std']:.4f}  shift {s['mean']:+.4f}  "
                  f"p={p:.3g}  below-chance {e['n_seeds_matched_below_chance']}/{e['n_seeds']}"
                  if p is not None else f"  {m}: n={e['n_seeds']}")
    return out
