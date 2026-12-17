"""Multi-seed, baseline and ablation sweeps + statistical analysis.

Everything here is resumable: each (model, seed, variant) writes its own result
JSON, and a re-run skips completed cells. A Kaggle session that dies at hour 8
picks up where it stopped.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_experiment import (ABLATION_VARIANTS, BudgetExceeded, run_single,
                                        run_svm)
from src.data.mitbih import ECGData, class_weights
from src.evaluation.metrics import aggregate_over_seeds
from src.statistics.tests import compare_against_baselines, holm_bonferroni, paired_comparison
from src.utils import make_experiment_id

PROPOSED = "ECGNet"
NEURAL_BASELINES = ["PlainCNN1D", "BiLSTM", "ResNet1D"]

# Metrics pulled out of each result for the multi-seed tables
FLAT_METRICS = {
    "macro_f1": lambda r: r["test_metrics"]["macro_f1"],
    "balanced_accuracy": lambda r: r["test_metrics"]["balanced_accuracy"],
    "accuracy": lambda r: r["test_metrics"]["accuracy"],
    "weighted_f1": lambda r: r["test_metrics"]["weighted_f1"],
    "cohen_kappa": lambda r: r["test_metrics"]["cohen_kappa"],
    "macro_f1_mc": lambda r: (r.get("test_metrics_mc") or {}).get("macro_f1"),
    "accuracy_mc": lambda r: (r.get("test_metrics_mc") or {}).get("accuracy"),
    "mc_accuracy_gain": lambda r: (r.get("test_metrics_mc") or {}).get(
        "accuracy_delta_vs_single_pass"),
    "train_macro_f1": lambda r: (r.get("split_metrics") or {}).get("train", {}).get("macro_f1"),
    "val_macro_f1_best": lambda r: (r.get("split_metrics") or {}).get("val", {}).get("macro_f1"),
    "generalisation_gap": lambda r: (r.get("split_metrics") or {}).get("gap_train_minus_test_macro_f1"),
    "ece": lambda r: r["calibration_raw"]["ece"],
    "brier": lambda r: r["calibration_raw"]["brier"],
    "nll": lambda r: r["calibration_raw"]["nll"],
    "coverage": lambda r: r["rejection"]["coverage"],
    "selective_accuracy": lambda r: r["rejection"]["selective_accuracy"],
    "accuracy_gain_from_rejection": lambda r: r["rejection"]["accuracy_gain_from_rejection"],
    "aurc": lambda r: r["risk_coverage"]["aurc"],
    # Fixed-coverage accuracy is the fair cross-model comparison: a validation-
    # derived operating point rejects nothing for a model whose error is already
    # below the target risk, so coverage at the operating point is not comparable.
    "acc_at_cov90": lambda r: (r.get("accuracy_at_coverage") or {}).get("acc@cov90"),
    "acc_at_cov80": lambda r: (r.get("accuracy_at_coverage") or {}).get("acc@cov80"),
    "acc_at_cov50": lambda r: (r.get("accuracy_at_coverage") or {}).get("acc@cov50"),
    "ood_auroc": lambda r: (r["ood"] or {}).get("detection", {}).get("auroc"),
    "ood_auprc": lambda r: (r["ood"] or {}).get("detection", {}).get("auprc"),
    "ood_fpr95": lambda r: (r["ood"] or {}).get("detection", {}).get("fpr_at_95tpr"),
    "train_time_s": lambda r: r.get("training", {}).get("train_time_s"),
}


def flatten(result: Dict) -> Dict:
    out = {"model": result["model"], "variant": result.get("variant"),
           "seed": result["seed"], "experiment_id": result["experiment_id"]}
    for k, fn in FLAT_METRICS.items():
        try:
            out[k] = fn(result)
        except (KeyError, TypeError):
            out[k] = None
    return out


# --------------------------------------------------------------------------- #
def select_imbalance_strategy(data: ECGData, cfg, io, device,
                              candidates: Optional[List[Dict]] = None,
                              seed: int = 0, epochs: int = 10) -> Dict:
    """Pick the imbalance-handling strategy on VALIDATION macro-F1.

    Runs the proposed model briefly under each candidate and returns the winner.
    The test set is not touched: selection reads `best_val_macro_f1` only.
    """
    candidates = candidates or [
        {"imbalance": "none", "class_weight_power": 0.0},
        {"imbalance": "class_weight", "class_weight_power": 0.5},
        {"imbalance": "class_weight", "class_weight_power": 1.0},
        {"imbalance": "balanced_sampler", "class_weight_power": 0.0},
    ]
    trials = []
    for c in candidates:
        cfg.training.imbalance = c["imbalance"]
        cfg.training.class_weight_power = c["class_weight_power"]
        tag = f"imb-{c['imbalance']}-p{c['class_weight_power']}"
        r = run_single(PROPOSED, seed, data, cfg, io, device, tag=tag,
                       epochs=epochs, resume=True, verbose=False)
        val_score = r["training"].get("best_val_macro_f1")
        trials.append({**c, "val_macro_f1": val_score, "experiment_id": r["experiment_id"]})
        print(f"  {tag:<34} val macro-F1 = {val_score:.4f}")

    best = max(trials, key=lambda t: (t["val_macro_f1"] if t["val_macro_f1"]
                                      is not None else -1))
    cfg.training.imbalance = best["imbalance"]
    cfg.training.class_weight_power = best["class_weight_power"]
    out = {"candidates": trials, "selected": best,
           "selection_criterion": "validation macro-F1", "test_set_used": False}
    io.save_json(out, "statistics", "imbalance_strategy_selection.json")
    print(f"  -> selected: {best['imbalance']} (power={best['class_weight_power']})")
    return out


def run_multiseed(data: ECGData, cfg, io, device, X_ood=None,
                  models: Optional[List[str]] = None,
                  seeds: Optional[List[int]] = None,
                  include_svm: bool = True, resume: bool = True,
                  deadline: Optional[float] = None) -> List[Dict]:
    models = models or [PROPOSED] + NEURAL_BASELINES
    seeds = seeds or list(cfg.experiment.seeds)
    rows: List[Dict] = []
    for model in models:
        for seed in seeds:
            try:
                r = run_single(model, seed, data, cfg, io, device, X_ood=X_ood,
                               resume=resume, deadline=deadline)
            except BudgetExceeded as exc:
                _write_rows(rows, io, "multiseed_raw_partial.csv")
                print(f"\n*** TIME BUDGET REACHED before {exc}. {len(rows)} runs complete. "
                      f"Commit this session, then re-run: finished runs are skipped. ***")
                return rows
            rows.append(flatten(r))
    if include_svm:
        for seed in seeds[:3]:      # SVM has far lower seed variance; 3 is plenty
            rows.append(flatten(run_svm(seed, data, cfg, io, X_ood=X_ood, resume=resume)))
    _write_rows(rows, io, "multiseed_raw.csv")
    return rows


def run_ablation(data: ECGData, cfg, io, device, X_ood=None,
                 seeds: Optional[List[int]] = None, resume: bool = True,
                 deadline: Optional[float] = None) -> List[Dict]:
    seeds = seeds or list(cfg.experiment.seeds)
    rows = []
    for variant in ABLATION_VARIANTS:
        for seed in seeds:
            try:
                r = run_single(PROPOSED, seed, data, cfg, io, device, X_ood=X_ood,
                               variant=variant, resume=resume, deadline=deadline)
            except BudgetExceeded as exc:
                _write_rows(rows, io, "ablation_raw_partial.csv")
                print(f"\n*** TIME BUDGET REACHED before {exc}. {len(rows)} runs complete. "
                      f"Commit this session, then re-run: finished runs are skipped. ***")
                return rows
            row = flatten(r)
            # Variant E is variant D plus the rejection stage; the difference
            # between them lives in the selective columns, not the full-coverage ones.
            row["applies_rejection"] = ABLATION_VARIANTS[variant]["reject"]
            rows.append(row)
    _write_rows(rows, io, "ablation_raw.csv")
    return rows


def _write_rows(rows: List[Dict], io, filename: str) -> None:
    import pandas as pd
    io.save_csv(pd.DataFrame(rows), "tables", filename)


# --------------------------------------------------------------------------- #
def aggregate_by_model(rows: List[Dict], key: str = "model") -> Dict[str, Dict]:
    import pandas as pd
    df = pd.DataFrame(rows)
    metrics = [m for m in FLAT_METRICS if m in df.columns]
    out = {}
    for name, grp in df.groupby(key, dropna=False):
        recs = grp.to_dict("records")
        out[str(name)] = aggregate_over_seeds(recs, metrics)
    return out


def statistical_analysis(rows: List[Dict], io, metric: str = "macro_f1",
                         proposed: str = PROPOSED, alpha: float = 0.05) -> Dict:
    """Seed-matched paired comparisons of the proposed model against every baseline."""
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df[df["variant"].isna()] if "variant" in df.columns else df

    prop = df[df["model"] == proposed].set_index("seed")[metric].dropna()
    if prop.empty:
        return {"error": f"no results for proposed model {proposed!r} on {metric!r}"}

    # Each baseline is paired against the proposed model on ITS OWN shared seed set.
    # Baselines legitimately differ in seed count (the SVM runs fewer), so a single
    # global proposed-vector would silently mis-pair runs.
    from src.statistics.tests import holm_bonferroni, paired_comparison
    comparisons: Dict[str, Dict] = {}
    for name in df["model"].unique():
        if name == proposed:
            continue
        b = df[df["model"] == name].set_index("seed")[metric].dropna()
        shared = sorted(set(prop.index) & set(b.index))
        if len(shared) < 2:
            print(f"  [skip] {name}: only {len(shared)} seed(s) matched with {proposed}")
            continue
        c = paired_comparison(prop.loc[shared].values, b.loc[shared].values,
                              proposed, str(name), alpha=alpha, seed=0)
        c["matched_seeds"] = [int(s) for s in shared]
        comparisons[str(name)] = c

    if not comparisons:
        return {"error": "no baseline had >=2 seeds matched with the proposed model"}

    names = list(comparisons)
    corr = holm_bonferroni([comparisons[n]["preferred_p"] for n in names], alpha)
    for i, n in enumerate(names):
        comparisons[n]["holm_adjusted_p"] = corr["adjusted_p"][i]
        comparisons[n]["significant_after_correction"] = corr["reject"][i]

    out = {"comparisons": comparisons, "multiple_comparison_correction": corr,
           "metric": metric, "proposed_model": proposed,
           "n_seeds_per_comparison": {n: comparisons[n]["n_seeds"] for n in names}}
    io.save_json(out, "statistics", f"paired_comparisons_{metric}.json")

    for name, c in out["comparisons"].items():
        flag = "*" if c["significant_after_correction"] else " "
        print(f"  {proposed} vs {name:<12} d={c['mean_difference']:+.4f} "
              f"[{c['ci95_low']:+.4f},{c['ci95_high']:+.4f}]  "
              f"p={c['preferred_p']:.4g} (Holm {c['holm_adjusted_p']:.4g}){flag}  "
              f"dz={c['cohens_dz']:+.2f} ({c['effect_size_label']})")
        if c.get("power_warning"):
            print(f"      NOTE: {c['power_warning']}")
    return out


def rejection_hypothesis_test(rows: List[Dict], io, proposed: str = PROPOSED) -> Dict:
    """Does rejection improve reliability? Tested, not assumed."""
    import pandas as pd
    from scipy import stats
    df = pd.DataFrame(rows)
    df = df[(df["model"] == proposed)]
    if "variant" in df.columns:
        df = df[df["variant"].isna()]
    gains = df["accuracy_gain_from_rejection"].dropna().values
    if len(gains) < 2:
        return {"error": "insufficient seeds"}
    t, p = stats.ttest_1samp(gains, 0.0)
    out = {
        "hypothesis": "selective accuracy > full-coverage accuracy",
        "n_seeds": int(len(gains)),
        "mean_gain": float(gains.mean()), "std_gain": float(gains.std(ddof=1)),
        "t_statistic": float(t), "p_value": float(p),
        "mean_coverage": float(df["coverage"].dropna().mean()),
        "supported": bool(gains.mean() > 0 and p < 0.05),
        "per_seed_gain": gains.tolist(),
        "note": ("A negative or non-significant gain is a valid finding and must be "
                 "reported as-is. Gain is bought with reduced coverage; report both."),
    }
    io.save_json(out, "statistics", "rejection_hypothesis.json")
    print(f"  rejection gain {out['mean_gain']:+.4f} +/- {out['std_gain']:.4f} "
          f"at coverage {out['mean_coverage']:.3f}, p={out['p_value']:.4g} "
          f"-> supported={out['supported']}")
    return out


ABLATION_STEPS = [("B_cnn_attn", "A_cnn", "attention"),
                  ("C_cnn_attn_drop_nomc", "B_cnn_attn", "per-block dropout"),
                  ("D_cnn_attn_mcdropout", "C_cnn_attn_drop_nomc", "MC averaging"),
                  ("E_full_with_rejection", "D_cnn_attn_mcdropout", "rejection")]


def ablation_statistics(ablation_rows: List[Dict], io,
                        metrics=("macro_f1", "ece", "aurc", "ood_auroc",
                                 "selective_accuracy"),
                        alpha: float = 0.05) -> Dict:
    """Seed-matched paired test for each incremental ablation step."""
    import pandas as pd
    from src.statistics.tests import paired_comparison
    df = pd.DataFrame(ablation_rows)
    out: Dict = {}
    for later, earlier, label in ABLATION_STEPS:
        a = df[df["variant"] == later].set_index("seed")
        b = df[df["variant"] == earlier].set_index("seed")
        shared = sorted(set(a.index) & set(b.index))
        step = {"added_component": label, "n_seeds": len(shared)}
        for m in metrics:
            if m not in a.columns or len(shared) < 2:
                continue
            x = a.loc[shared, m].astype(float).values
            y = b.loc[shared, m].astype(float).values
            if np.allclose(x, y):
                step[m] = {"mean_difference": 0.0, "identical_by_construction": True}
                continue
            step[m] = paired_comparison(x, y, later, earlier, alpha=alpha)
        out[f"{earlier}->{later}"] = step
    io.save_json(out, "statistics", "ablation_paired_tests.json")
    for k, step in out.items():
        print(f"  {step['added_component']:<18}", end="")
        for m in ("macro_f1", "ece", "aurc", "ood_auroc"):
            e = step.get(m)
            if not e:
                continue
            if e.get("identical_by_construction"):
                print(f" {m} =", end="")
            else:
                print(f" {m} {e['mean_difference']:+.4f}(p={e['preferred_p']:.2g})", end="")
        print()
    return out
