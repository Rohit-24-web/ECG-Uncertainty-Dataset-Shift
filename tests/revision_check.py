"""Checks for the revision modules. Synthetic data only; runs on CPU in a few minutes.

    python tests/revision_check.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_experiment import run_single
from src.data.beat_annotated import BeatSet, load_annotated, record_label_broadcast_error
from src.evaluation.compute_cost import benchmark_model, hardware_report
from src.models.architectures import build_model
from src.models.classical import select_and_fit
from src.models.sngp import SNGPResNet1D
from src.models.svm_baseline import extract_features as handcrafted
from src.training.trainer import Trainer
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.uncertainty.shift_detectors import (GDADensityDetector, KNNDetector, LastLayerLaplace,
                                             MahalanobisDetector, energy_score, ensemble_scores,
                                             extract_features, msp_score)
from src.uncertainty.stratified_auroc import (cluster_bootstrap_auroc, mixture_decomposition,
                                              pairwise_auroc)
from src.utils import ResultsIO, get_device, load_config, set_seed
from tests.sanity_check import make_synth_data, synth_dataset

OK = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    OK.append(name)
    print(f"  PASS  {name} {detail}")


def main():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg.training.epochs, cfg.training.patience, cfg.training.num_workers = 3, 99, 0
    cfg.training.batch_size = 64
    dev = get_device()
    set_seed(0)
    data = make_synth_data(cfg, 1500, 300, 500)
    X_ext, _ = synth_dataset(400, 187, seed=99, shift=0.4)

    print("[1] seeded MC dropout reproduces exactly")
    m = build_model("ECGNet", cfg).to(dev)
    a = mc_dropout_predict(m, data.X_test, dev, 8, 128)
    b = mc_dropout_predict(m, data.X_test, dev, 8, 128)
    ok("mc_seeded_identical", np.array_equal(a["predictive_entropy"], b["predictive_entropy"]))
    c = mc_dropout_predict(m, data.X_test, dev, 8, 128, seed=None)
    d = mc_dropout_predict(m, data.X_test, dev, 8, 128, seed=None)
    ok("mc_unseeded_differs", not np.array_equal(c["predictive_entropy"], d["predictive_entropy"]),
       "(confirms the original source of the Table 8/9 drift)")

    print("[2] train two seeds of ResNet1D")
    models = []
    for s in (0, 1):
        set_seed(s)
        mm = build_model("ResNet1D", cfg).to(dev)
        Trainer(mm, cfg, dev, verbose=False).fit(data.X_train, data.y_train, data.X_val,
                                                data.y_val, seed=s, epochs=2)
        models.append(mm)

    print("[3] feature-space and output detectors")
    tr = extract_features(models[0], data.X_train, dev)
    te = extract_features(models[0], data.X_test, dev)
    ex = extract_features(models[0], X_ext, dev)
    ok("features_shape", tr["features"].shape == (len(data.X_train), 128), str(tr["features"].shape))
    for name, det in [("mahalanobis", MahalanobisDetector()), ("knn", KNNDetector(k=10)),
                      ("gda_density", GDADensityDetector())]:
        det.fit(tr["features"], data.y_train)
        s_te, s_ex = det.score(te["features"]), det.score(ex["features"])
        ok(f"{name}_finite", np.isfinite(s_te).all() and np.isfinite(s_ex).all(),
           f"AUROC={pairwise_auroc(s_te, s_ex):.3f}")
    ok("msp_energy", np.isfinite(msp_score(te["logits"])).all() and
       np.isfinite(energy_score(te["logits"])).all())
    probs = [torch.softmax(torch.tensor(extract_features(mm, data.X_test, dev)["logits"]), 1).numpy()
             for mm in models]
    ens = ensemble_scores(probs)
    ok("ensemble_mi_nonneg", (ens["mutual_information"] >= 0).all())

    print("[4] last-layer Laplace")
    va = extract_features(models[0], data.X_val, dev)
    la = LastLayerLaplace(models[0].fc, n_samples=30).fit_ggn(tr["features"])
    tau = la.tune_prior(va["features"], data.y_val)
    p = la.predict(te["features"])
    ok("laplace_probs", np.allclose(p.sum(1), 1, atol=1e-6), f"tau={tau}")

    print("[5] SNGP trains, accumulates precision, predicts variance")
    set_seed(0)
    sn = SNGPResNet1D(num_classes=5).to(dev)
    Trainer(sn, cfg, dev, verbose=False).fit(data.X_train, data.y_train, data.X_val,
                                            data.y_val, seed=0, epochs=1)
    sn.gp.reset_precision(); sn.gp.accumulate = True; sn.train()
    with torch.no_grad():
        for i in range(0, len(data.X_train), 256):
            sn(torch.from_numpy(data.X_train[i:i + 256]).to(dev))
    sn.gp.accumulate = False; sn.gp.finalize(); sn.eval()
    pr, var = sn.predict_with_variance(torch.from_numpy(X_ext[:64]).to(dev))
    ok("sngp_variance", torch.isfinite(var).all().item() and (var > 0).all().item())

    print("[6] mixture decomposition identity (equation *)")
    rng = np.random.default_rng(0)
    y_s = rng.choice(5, 3000, p=[.8, .05, .08, .02, .05]); y_e = rng.choice(5, 1500, p=[.6, .1, .2, .05, .05])
    s_s = rng.gamma(2, .2 + .1 * y_s); s_e = rng.gamma(2, .22 + .1 * y_e)
    dec = mixture_decomposition(s_s, y_s, s_e, y_e, range(5))
    ok("decomposition_exact", dec["identity_error"] < 1e-9, f"err={dec['identity_error']:.2e}")
    rec_s = np.repeat(np.arange(60), 50); rec_e = np.repeat(np.arange(300), 5)
    cb = cluster_bootstrap_auroc(s_s, rec_s, s_e, rec_e, n_boot=200)
    ok("cluster_bootstrap", cb["ci_low"] <= cb["auroc"] <= cb["ci_high"],
       f"{cb['auroc']:.3f} [{cb['ci_low']:.3f},{cb['ci_high']:.3f}]")

    print("[7] classical baselines with validation-only selection")
    F_tr, F_va = handcrafted(data.X_train[:600]), handcrafted(data.X_val)
    for nm in ("LogReg", "DecisionTree", "RandomForest", "MLP"):
        r = select_and_fit(nm, F_tr, data.y_train[:600], F_va, data.y_val)
        ok(f"classical_{nm}", 0 <= r["val_macro_f1"] <= 1, f"val F1={r['val_macro_f1']:.3f} {r['best_params']}")

    print("[8] compute-cost benchmark")
    rows = benchmark_model("ECGNet", build_model("ECGNet", cfg), dev, mc_samples=4,
                           ensemble_members=[build_model("ECGNet", cfg) for _ in range(2)],
                           batches=(1, 64))
    ok("cost_rows", len(rows) == 6 and all(r["ms_per_beat"] > 0 for r in rows),
       f"| hw={hardware_report()['cpu'][:40]}")

    print("[9] annotated WFDB loader + label-broadcast audit")
    import wfdb
    d = Path(tempfile.mkdtemp())
    fs, dur = 360, 60
    t = np.arange(fs * dur) / fs
    beats_t = np.arange(0.5, dur - 1, 0.8)
    sig = np.zeros_like(t)
    for bt in beats_t:
        sig += np.exp(-((t - bt) ** 2) / (2 * 0.01 ** 2)) + 0.25 * np.exp(-((t - bt - 0.25) ** 2) / (2 * 0.04 ** 2))
    sig += 0.01 * np.random.default_rng(0).standard_normal(len(t))
    sym = ["V" if i % 7 == 3 else "N" for i in range(len(beats_t))]
    for rid in ("900", "901"):
        wfdb.wrsamp(rid, fs=fs, units=["mV"], sig_name=["MLII"], p_signal=sig[:, None],
                    fmt=["16"], write_dir=str(d))
        wfdb.wrann(rid, "atr", np.round(beats_t * fs).astype(int), symbol=sym, write_dir=str(d))
    bs = load_annotated(d, "mitdb", cfg)
    ok("annotated_shapes", bs.X.shape[1] == 187 and len(bs.X) == len(bs.y) == len(bs.record),
       f"beats={len(bs.X)} classes={bs.class_counts()}")
    bd = load_annotated(d, "mitdb", cfg, peaks="detector")
    ok("detector_peaks", len(bd.X) > 0.8 * len(bs.X), f"detector-matched beats={len(bd.X)}")
    br = record_label_broadcast_error(bs, target_class=2)
    ok("broadcast_error", 0.8 < br["mislabel_rate"] < 0.9,
       f"rate={br['mislabel_rate']:.3f} (true V fraction 1/7 -> expected ~0.857)")

    print("[10] run_single records train/val/test metrics")
    io = ResultsIO(tempfile.mkdtemp())
    cfg.uncertainty.mc_samples = 4
    r = run_single("PlainCNN1D", 0, data, cfg, io, dev, X_ood=X_ext, epochs=1,
                   resume=False, verbose=False)
    sm = r["split_metrics"]
    ok("split_metrics", all(k in sm for k in ("train", "val", "test")),
       f"train {sm['train']['macro_f1']:.3f} / test {sm['test']['macro_f1']:.3f}")

    print(f"\nALL {len(OK)} REVISION CHECKS PASSED")


if __name__ == "__main__":
    main()
