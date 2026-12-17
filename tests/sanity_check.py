"""End-to-end pipeline sanity check.

Runs the ENTIRE pipeline (train -> calibrate -> MC-dropout -> reject -> OOD ->
stats -> figures -> leakage audit) on a small synthetic dataset with the same
shapes and value ranges as the real data. Catches shape errors, NaNs, CUDA
errors, label errors and IO errors in ~1 minute instead of after a 3-hour sweep.

Usage:
    python tests/sanity_check.py                  # synthetic, no Kaggle needed
    python tests/sanity_check.py --real           # real data subset, on Kaggle
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_experiment import ABLATION_VARIANTS, run_single, run_svm
from src.data.mitbih import ECGData, SplitInfo, class_weights
from src.evaluation.leakage_audit import print_audit, run_leakage_audit
from src.evaluation.metrics import aggregate_over_seeds
from src.preprocessing.signal_ops import (detect_r_peaks, extract_beats_kachuee,
                                          preprocess_record_to_beats, validate_batch)
from src.statistics.tests import paired_comparison
from src.utils import ResultsIO, environment_report, get_device, load_config, set_seed
from src.visualization import figures as F


# --------------------------------------------------------------------------- #
def synth_beat(cls: int, length: int, rng: np.random.Generator) -> np.ndarray:
    """Crude class-conditional beat shapes; enough structure to be learnable."""
    t = np.linspace(0, 1, length)
    r_pos = 0.12 + 0.02 * rng.standard_normal()
    width = {0: 0.030, 1: 0.028, 2: 0.070, 3: 0.050, 4: 0.045}[cls]
    amp = {0: 1.0, 1: 0.9, 2: 1.25, 3: 1.1, 4: 0.7}[cls]
    sig = amp * np.exp(-((t - r_pos) ** 2) / (2 * width ** 2))
    sig += 0.22 * np.exp(-((t - r_pos - 0.30) ** 2) / (2 * 0.055 ** 2))   # T-wave
    if cls == 1:
        sig += 0.16 * np.exp(-((t - r_pos + 0.06) ** 2) / (2 * 0.02 ** 2))  # P-wave
    if cls == 2:
        sig -= 0.28 * np.exp(-((t - r_pos - 0.09) ** 2) / (2 * 0.05 ** 2))
    if cls == 4:
        sig += 0.30 * (t > r_pos - 0.02) * (t < r_pos + 0.01)               # pacing spike
    sig += 0.05 * rng.standard_normal(length)
    tail = int(length * rng.uniform(0.55, 1.0))
    sig[tail:] = 0.0
    lo, hi = sig.min(), sig.max()
    return ((sig - lo) / (hi - lo + 1e-8)).astype(np.float32)


def synth_dataset(n: int, length: int, seed: int, shift: float = 0.0):
    """Class-imbalanced synthetic set. `shift` mimics domain shift for the OOD arm."""
    rng = np.random.default_rng(seed)
    probs = np.array([0.83, 0.03, 0.09, 0.01, 0.04])
    y = rng.choice(5, size=n, p=probs)
    X = np.stack([synth_beat(int(c), length, rng) for c in y])
    if shift:
        X = np.clip(X * (1 - shift) + shift * rng.random(X.shape).astype(np.float32), 0, 1)
    return X.astype(np.float32), y.astype(np.int64)


def make_synth_data(cfg, n_train=3000, n_val=600, n_test=900) -> ECGData:
    L = cfg.representation.input_length
    Xtr, ytr = synth_dataset(n_train, L, seed=1)
    Xva, yva = synth_dataset(n_val, L, seed=2)
    Xte, yte = synth_dataset(n_test, L, seed=3)
    info = SplitInfo("synthetic", False, len(ytr), len(yva), len(yte),
                     cfg.data.val_fraction, 0, "synthetic", "SANITY CHECK ONLY")
    return ECGData(Xtr, ytr, Xva, yva, Xte, yte, info)


# --------------------------------------------------------------------------- #
def check_signal_ops(cfg) -> None:
    print("\n[1] signal ops")
    rng = np.random.default_rng(0)
    fs_in, dur = 500.0, 10.0
    t = np.arange(0, dur, 1 / fs_in)
    hr = 72 / 60
    ecg = np.zeros_like(t)
    for k in range(int(dur * hr)):
        c = k / hr + 0.15
        ecg += 1.0 * np.exp(-((t - c) ** 2) / (2 * 0.012 ** 2))
        ecg += 0.25 * np.exp(-((t - c - 0.28) ** 2) / (2 * 0.045 ** 2))
    ecg += 0.05 * np.sin(2 * np.pi * 0.3 * t) + 0.02 * rng.standard_normal(len(t))

    peaks = detect_r_peaks(ecg, fs_in)
    assert 5 <= len(peaks) <= 25, f"implausible R-peak count: {len(peaks)}"
    print(f"    R-peaks detected: {len(peaks)} (expected ~{int(dur * hr)})")

    beats = preprocess_record_to_beats(ecg, fs_in, cfg, max_beats=5)
    assert beats.shape[1] == cfg.representation.input_length, beats.shape
    assert beats.shape[0] > 0, "no beats extracted"
    ok, issues = validate_batch(beats, cfg.representation.input_length, "ptbxl_synth")
    assert ok, issues
    print(f"    beats {beats.shape}, range [{beats.min():.3f}, {beats.max():.3f}]  OK")


def check_models(cfg, device) -> None:
    print("\n[2] models: forward/backward, shapes, MC-dropout variance")
    from src.models.architectures import MODEL_REGISTRY, build_model
    from src.uncertainty.mc_dropout import mc_dropout_predict
    L = cfg.representation.input_length
    x = torch.rand(8, L, device=device)
    for name in MODEL_REGISTRY:
        m = build_model(name, cfg).to(device)
        out = m(x)
        assert out.shape == (8, cfg.data.num_classes), (name, out.shape)
        out.sum().backward()
        assert all(p.grad is not None or not p.requires_grad for p in m.parameters()), name
        print(f"    {name:<12} logits {tuple(out.shape)}  "
              f"params {sum(p.numel() for p in m.parameters()):,}  OK")

    m = build_model("ECGNet", cfg).to(device)
    u = mc_dropout_predict(m, np.random.rand(64, L).astype(np.float32), device,
                           mc_samples=10, batch_size=32)
    assert u["predictive_variance"].mean() > 0, "MC-Dropout produced zero variance"
    assert np.allclose(u["mean_probs"].sum(1), 1.0, atol=1e-4)
    assert (u["predictive_entropy"] >= -1e-6).all()
    assert (u["mutual_information"] >= -1e-3).all(), "negative epistemic uncertainty"
    print(f"    MC-Dropout: mean var {u['predictive_variance'].mean():.5f}, "
          f"mean MI {u['mutual_information'].mean():.5f}  OK")


def check_no_dropout_is_deterministic(cfg, device) -> None:
    print("\n[3] dropout=0 must give zero MC variance (guards the ablation)")
    from src.models.architectures import build_model
    from src.uncertainty.mc_dropout import mc_dropout_predict
    m = build_model("ECGNet", cfg, dropout=0.0).to(device)
    u = mc_dropout_predict(m, np.random.rand(32, cfg.representation.input_length
                                             ).astype(np.float32), device, 8, 32)
    assert u["predictive_variance"].max() < 1e-8, "dropout=0 still stochastic"
    print("    variance == 0 with dropout=0  OK")


def check_rejection_and_stats() -> None:
    print("\n[4] rejection + statistics")
    from src.uncertainty.rejection import (evaluate_rejection, risk_coverage_curve,
                                           select_threshold)
    rng = np.random.default_rng(0)
    n = 4000
    scores = rng.random(n)
    correct = rng.random(n) > (0.05 + 0.5 * scores)      # error grows with uncertainty
    y = rng.integers(0, 5, n)
    pred = np.where(correct, y, (y + 1) % 5)

    pol = select_threshold(scores[:2000], correct[:2000], 0.10)
    assert pol.fitted_on == "validation"
    rej = evaluate_rejection(y[2000:], pred[2000:], scores[2000:], pol, 5)
    assert rej["selective_accuracy"] > rej["full_accuracy"], "rejection did not help"
    rc = risk_coverage_curve(scores[2000:], correct[2000:])
    assert rc["coverage"][-1] == 1.0 and 0 <= rc["aurc"] <= 1
    print(f"    coverage {rej['coverage']:.3f}  full-acc {rej['full_accuracy']:.4f} "
          f"-> sel-acc {rej['selective_accuracy']:.4f}  AURC {rc['aurc']:.4f}  OK")

    a = [0.80, 0.82, 0.81, 0.83, 0.79]
    b = [0.76, 0.78, 0.77, 0.79, 0.75]
    cmp5 = paired_comparison(a, b, "prop", "base")
    assert cmp5["wilcoxon_underpowered"], "n=5 Wilcoxon should be flagged underpowered"
    cmp10 = paired_comparison(a * 2, b * 2, "prop", "base")
    assert not cmp10["wilcoxon_underpowered"]
    print(f"    n=5 min Wilcoxon p = {cmp5['min_achievable_wilcoxon_p']:.4f} (flagged)")
    print(f"    n=10 min Wilcoxon p = {cmp10['min_achievable_wilcoxon_p']:.5f}  OK")


def check_calibration() -> None:
    print("\n[5] calibration + temperature scaling")
    from src.uncertainty.calibration import (TemperatureScaler, calibration_report)
    rng = np.random.default_rng(0)
    n, c = 3000, 5
    y = rng.integers(0, c, n)
    logits = rng.standard_normal((n, c))
    logits[np.arange(n), y] += 1.5
    logits *= 3.0                                     # deliberately overconfident
    rep = calibration_report(np.exp(logits - logits.max(1, keepdims=True)) /
                             np.exp(logits - logits.max(1, keepdims=True)).sum(1, keepdims=True),
                             y, c)
    ts = TemperatureScaler()
    T = ts.fit(logits[:1500], y[:1500])
    after = calibration_report(ts.transform(logits[1500:]), y[1500:], c)
    assert T > 1.0, f"expected T>1 for overconfident logits, got {T:.3f}"
    assert after["ece"] < rep["ece"], "temperature scaling failed to improve ECE"
    print(f"    T = {T:.3f}   ECE {rep['ece']:.4f} -> {after['ece']:.4f}  OK")


def check_full_pipeline(cfg, io, device) -> None:
    print(f"\n[6] full pipeline on synthetic data "
          f"({cfg.experiment.sanity_epochs} epochs, 2 seeds)")
    data = make_synth_data(cfg)
    X_ood, _ = synth_dataset(800, cfg.representation.input_length, seed=99, shift=0.45)

    ok, issues = validate_batch(data.X_train, cfg.representation.input_length, "X_train")
    assert ok, issues
    pw = cfg.training.get("class_weight_power", 1.0)
    print(f"    class weights (power={pw}): "
          f"{np.round(class_weights(data.y_train, 5, power=pw), 3)}")

    results = []
    for seed in (0, 1):
        r = run_single("ECGNet", seed, data, cfg, io, device, X_ood=X_ood,
                       epochs=cfg.experiment.sanity_epochs, resume=False, verbose=False)
        results.append(r)
        # Learning check: must beat the majority-class-only degenerate solution.
        assert r["test_metrics"]["balanced_accuracy"] > 0.20, (
            "model failed to learn on synthetic data - check LR, class weights, "
            f"or label handling (bal-acc={r['test_metrics']['balanced_accuracy']:.4f})")
        print(f"    seed {seed}: macroF1 {r['test_metrics']['macro_f1']:.4f}  "
              f"ECE {r['calibration_raw']['ece']:.4f}  "
              f"cov {r['rejection']['coverage']:.3f}  "
              f"OOD AUROC {r['ood']['detection']['auroc']:.4f}")

    base = [run_single("PlainCNN1D", s, data, cfg, io, device, X_ood=X_ood,
                       epochs=cfg.experiment.sanity_epochs, resume=False, verbose=False)
            for s in (0, 1)]
    svm = run_svm(0, data, cfg, io, X_ood=X_ood, resume=False, verbose=False)
    print(f"    SVM macroF1 {svm['test_metrics']['macro_f1']:.4f} "
          f"({svm['model_info']['n_features']} handcrafted features)")

    for name, variant in list(ABLATION_VARIANTS.items())[:2]:
        r = run_single("ECGNet", 0, data, cfg, io, device, variant=name,
                       epochs=1, resume=False, verbose=False)
        print(f"    ablation {name}: macroF1 {r['test_metrics']['macro_f1']:.4f}")

    agg = aggregate_over_seeds([r["test_metrics"] for r in results], ["macro_f1"])
    print(f"    aggregate macroF1 {agg['macro_f1']['mean']:.4f} "
          f"+/- {agg['macro_f1']['std']:.4f}")

    audit = run_leakage_audit(data, cfg)
    print_audit(audit)
    assert audit["n_fail"] == 0, "leakage audit reported a FAIL"

    print("\n[7] figures")
    outdir = io.results / "figures"
    F.fig_class_distribution({"train": {int(k): int(v) for k, v in
                                        zip(*np.unique(data.y_train, return_counts=True))},
                              "test": {int(k): int(v) for k, v in
                                       zip(*np.unique(data.y_test, return_counts=True))}},
                             list(cfg.data.class_names), outdir)
    F.fig_example_signals(data.X_test, data.y_test, list(cfg.data.class_names), outdir)
    F.fig_training_curves(io.load_json("logs", f"{results[0]['experiment_id']}_history.json"),
                          outdir)
    F.fig_confusion_matrix(results[0]["test_metrics"]["confusion_matrix"],
                           list(cfg.data.class_names), outdir)
    F.fig_per_class(results[0]["test_metrics"]["per_class"], outdir)
    F.fig_reliability(results[0]["calibration_raw"]["reliability_bins"],
                      results[0]["calibration_raw"]["ece"], outdir)
    d = np.load(io.path("predictions", f"{results[0]['experiment_id']}_test.npz"))
    o = np.load(io.path("predictions", f"{results[0]['experiment_id']}_ood.npz"))
    F.fig_uncertainty_distributions(d["score"], o["scores"],
                                    cfg.uncertainty.primary_score, outdir)
    F.fig_risk_coverage({"ECGNet": results[0]["risk_coverage"]}, outdir)
    F.fig_ood_roc(d["score"], o["scores"], results[0]["ood"]["detection"]["auroc"], outdir)
    F.fig_accuracy_vs_confidence(d["confidence"], (d["y_pred"] == d["y_true"]), outdir)
    F.fig_model_comparison({"ECGNet": agg["macro_f1"],
                            "PlainCNN1D": aggregate_over_seeds(
                                [b["test_metrics"] for b in base], ["macro_f1"])["macro_f1"]},
                           "macro_f1", outdir)
    n_fig = len(list(outdir.glob("*.png")))
    print(f"    {n_fig} figures written to {outdir}")
    assert n_fig >= 10, f"expected >=10 figures, got {n_fig}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.training.epochs = cfg.experiment.sanity_epochs
    cfg.training.patience = 99
    cfg.training.num_workers = 0
    cfg.uncertainty.mc_samples = 10
    cfg.experiment.sanity_epochs = 8

    environment_report()
    device = get_device()
    set_seed(0, True)

    outdir = args.outdir or tempfile.mkdtemp(prefix="ecg_sanity_")
    io = ResultsIO(outdir)
    print(f"sanity outputs -> {outdir}")

    check_signal_ops(cfg)
    check_models(cfg, device)
    check_no_dropout_is_deterministic(cfg, device)
    check_rejection_and_stats()
    check_calibration()
    check_full_pipeline(cfg, io, device)

    print("\n" + "=" * 62)
    print("ALL SANITY CHECKS PASSED - safe to run full experiments")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
