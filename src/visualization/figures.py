"""Publication figures. Every function takes REAL result arrays; none invent data.

All figures are saved as both PNG (300 dpi) and PDF (vector) into results/figures/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "figure.autolayout": True,
})


def _save(fig, outdir: str | Path, name: str) -> List[str]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = outdir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def fig_class_distribution(counts: Dict[str, Dict[int, int]], class_names: List[str],
                           outdir, name="fig01_class_distribution"):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    splits = list(counts)
    width = 0.8 / len(splits)
    x = np.arange(len(class_names))
    for i, sp in enumerate(splits):
        vals = [counts[sp].get(j, 0) for j in range(len(class_names))]
        ax.bar(x + i * width, vals, width, label=sp)
    ax.set_xticks(x + width * (len(splits) - 1) / 2)
    ax.set_xticklabels(class_names)
    ax.set_yscale("log")
    ax.set_ylabel("Beats (log scale)")
    ax.set_title("AAMI class distribution per split")
    ax.legend(frameon=False)
    return _save(fig, outdir, name)


def fig_example_signals(X: np.ndarray, y: np.ndarray, class_names: List[str],
                        outdir, fs: float = 125.0, name="fig02_example_beats"):
    n = len(class_names)
    fig, axes = plt.subplots(1, n, figsize=(2.1 * n, 2.2), sharey=True)
    t = np.arange(X.shape[1]) / fs
    for c, ax in enumerate(np.atleast_1d(axes)):
        idx = np.where(y == c)[0]
        if idx.size:
            ax.plot(t, X[idx[0]], lw=0.9)
        ax.set_title(f"{class_names[c]} (n={idx.size})", fontsize=8)
        ax.set_xlabel("s")
    np.atleast_1d(axes)[0].set_ylabel("normalised amplitude")
    return _save(fig, outdir, name)


def fig_training_curves(history: List[Dict], outdir, monitor="val_macro_f1",
                        name="fig03_training_curves"):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.8))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(frameon=False)
    if monitor in history[0]:
        ax[1].plot(ep, [h[monitor] for h in history], color="tab:green")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel(monitor)
    fig.suptitle("Training dynamics", y=1.03)
    return _save(fig, outdir, name)


def fig_confusion_matrix(cm: Sequence[Sequence[int]], class_names: List[str], outdir,
                         name="fig04_confusion_matrix", normalise=True, title=None):
    M = np.asarray(cm, dtype=float)
    disp = M / np.clip(M.sum(axis=1, keepdims=True), 1, None) if normalise else M
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(disp, cmap="Blues", vmin=0, vmax=disp.max())
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title or ("Row-normalised confusion matrix" if normalise
                           else "Confusion matrix"))
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            txt = f"{disp[i, j]:.2f}" if normalise else f"{int(M[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if disp[i, j] > disp.max() * 0.6 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, outdir, name)


def fig_model_comparison(agg: Dict[str, Dict], metric: str, outdir,
                         name="fig05_model_comparison"):
    """agg: {model_name: {'mean':..,'std':..}} from aggregate_over_seeds."""
    names = list(agg)
    means = [agg[n]["mean"] for n in names]
    stds = [agg[n]["std"] for n in names]
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.bar(names, means, yerr=stds, capsize=4, color="tab:blue", alpha=0.85)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} across seeds (mean $\\pm$ SD)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, outdir, name)


def fig_per_class(per_class: Dict[str, Dict[str, float]], outdir,
                  name="fig06_per_class"):
    classes = list(per_class)
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(classes)); w = 0.26
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for i, m in enumerate(metrics):
        ax.bar(x + i * w, [per_class[c][m] for c in classes], w, label=m)
    ax.set_xticks(x + w); ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.02); ax.set_ylabel("score")
    ax.set_title("Per-class performance"); ax.legend(frameon=False, ncol=3)
    return _save(fig, outdir, name)


def fig_reliability(bins: List[Dict], ece: float, outdir,
                    name="fig07_reliability", title="Reliability diagram"):
    centres = [(b["bin_lower"] + b["bin_upper"]) / 2 for b in bins]
    accs = [b["accuracy"] if b["accuracy"] is not None else np.nan for b in bins]
    counts = np.array([b["count"] for b in bins], dtype=float)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(4.0, 4.4),
                                  gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.plot(centres, accs, "o-", color="tab:red", ms=4, label="model")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1)
    ax.set_title(f"{title}  (ECE = {ece:.4f})")
    ax.legend(frameon=False, fontsize=8)
    ax2.bar(centres, counts / max(counts.sum(), 1), width=1.0 / len(bins) * 0.9,
            color="tab:grey")
    ax2.set_xlabel("confidence"); ax2.set_ylabel("frac.")
    return _save(fig, outdir, name)


def fig_uncertainty_distributions(id_scores, ood_scores, score_name, outdir,
                                  name="fig08_id_vs_ood_uncertainty"):
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    bins = np.linspace(min(id_scores.min(), ood_scores.min()),
                       max(id_scores.max(), ood_scores.max()), 60)
    ax.hist(id_scores, bins=bins, density=True, alpha=0.6, label="ID (MIT-BIH test)")
    ax.hist(ood_scores, bins=bins, density=True, alpha=0.6, label="External (PTB-XL)")
    ax.axvline(np.median(id_scores), color="tab:blue", ls="--", lw=1)
    ax.axvline(np.median(ood_scores), color="tab:orange", ls="--", lw=1)
    ax.set_xlabel(score_name.replace("_", " ")); ax.set_ylabel("density")
    ax.set_title("Uncertainty under domain shift"); ax.legend(frameon=False)
    return _save(fig, outdir, name)


def fig_risk_coverage(curves: Dict[str, Dict], outdir, name="fig09_risk_coverage"):
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for label, c in curves.items():
        ax.plot(c["coverage"], c["selective_risk"], label=f"{label} (AURC={c['aurc']:.4f})")
    ax.set_xlabel("coverage"); ax.set_ylabel("selective risk (error rate)")
    ax.set_title("Risk-coverage curve"); ax.legend(frameon=False, fontsize=8)
    return _save(fig, outdir, name)


def fig_ood_roc(id_scores, ood_scores, auroc: float, outdir, name="fig10_ood_roc"):
    from sklearn.metrics import roc_curve
    y = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    s = np.concatenate([id_scores, ood_scores])
    fpr, tpr, _ = roc_curve(y, s)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.plot(fpr, tpr, lw=1.6, label=f"AUROC = {auroc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax.set_xlabel("FPR (ID flagged as external)")
    ax.set_ylabel("TPR (external detected)")
    ax.set_title("OOD detection by uncertainty"); ax.legend(frameon=False, fontsize=8)
    return _save(fig, outdir, name)


def fig_ablation(agg: Dict[str, Dict], metric: str, outdir, name="fig11_ablation"):
    names = list(agg)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.errorbar(range(len(names)), [agg[n]["mean"] for n in names],
                yerr=[agg[n]["std"] for n in names], fmt="o-", capsize=4)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel(metric); ax.set_title(f"Ablation: {metric}")
    return _save(fig, outdir, name)


def fig_accuracy_vs_confidence(confidence: np.ndarray, correct: np.ndarray, outdir,
                               n_bins: int = 15, name="fig12_accuracy_vs_confidence"):
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (confidence >= lo) & (confidence <= hi)
        if m.sum() < 5:
            continue
        xs.append((lo + hi) / 2); ys.append(correct[m].mean()); ns.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    sizes = 12 + 60 * np.asarray(ns) / max(max(ns), 1)
    ax.scatter(xs, ys, s=sizes, alpha=0.8)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("mean confidence"); ax.set_ylabel("empirical accuracy")
    ax.set_title("Confidence vs correctness")
    return _save(fig, outdir, name)


def fig_class_matched_ood(sweep: Dict, outdir, name="fig13_class_matched_ood"):
    """Uncorrected vs class-matched OOD AUROC per architecture (mean ± SD)."""
    models = list(sweep["per_model"])
    u = [sweep["per_model"][m]["auroc_uncorrected"] for m in models]
    c = [sweep["per_model"][m]["auroc_class_matched"] for m in models]
    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    ax.bar(x - w / 2, [e["mean"] for e in u], w, yerr=[e["std"] for e in u],
           capsize=3, label="all beats")
    ax.bar(x + w / 2, [e["mean"] for e in c], w, yerr=[e["std"] for e in c],
           capsize=3, label="normal beats only (class-matched)")
    ax.axhline(0.5, color="k", ls="--", lw=1, label="chance")
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("OOD AUROC (entropy)"); ax.set_ylim(0, 1)
    ax.set_title("External-domain detection before and after class matching")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    return _save(fig, outdir, name)
