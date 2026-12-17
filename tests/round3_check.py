"""Checks for Part IV (sections 39-41) on SYNTHETIC data only.

Builds synthetic WFDB databases in which supraventricular beats arrive EARLY (as in real
ECGs), so the RR features have something real to find, plus a synthetic CinC-format PTB-XL
record (.hea + .mat). Nothing here touches or validates real data.

    python tests/round3_check.py
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import round2 as R2
from experiments import round3 as R3
from experiments.revision_detectors import run_detector_benchmark
from experiments.run_annotated import run_annotated_section
from src.data.beat_annotated import DS1, DS2, load_annotated
from src.data.rr_features import N_RR, RRScaler, append_rr, rr_features
from src.models.architectures import build_model
from src.preprocessing.signal_ops import preprocess_record_to_beats
from src.training.trainer import FocalLoss
from src.uncertainty.shift_detectors import extract_features
from src.utils import ResultsIO, get_device, load_config, set_seed
from tests.sanity_check import make_synth_data

OK = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    OK.append(name)
    print(f"  PASS  {name} {detail}")


def write_rr_db(d: Path, ids, fs=360, dur=45, lead="MLII", seed0=0):
    """N/S/V/F beats; S beats come 35 % early and are followed by a compensatory pause,
    V beats come 25 % early. Morphology of S is nearly normal - only timing marks it."""
    import wfdb
    d.mkdir(parents=True, exist_ok=True)
    for j, rid in enumerate(ids):
        rng = np.random.default_rng(seed0 + j)
        base = rng.uniform(0.65, 0.95)                    # each patient's own rhythm
        p = np.array([0.72, 0.1 + 0.04 * (j % 3), 0.13, 0.03 + 0.02 * (j % 2)])
        t_beats, syms, t = [], [], 0.5
        while t < dur - 1.5:
            s = rng.choice(["N", "A", "V", "F"], p=p / p.sum())
            if s == "A":
                t += 0.65 * base
            elif s == "V":
                t += 0.75 * base
            else:
                t += base * rng.uniform(0.97, 1.03)
            t_beats.append(t); syms.append(s)
            if s in ("A", "V"):
                t += 0.35 * base                          # compensatory pause
        tt = np.arange(int(fs * dur)) / fs
        sig = 0.02 * rng.standard_normal(len(tt))
        for bt, s in zip(t_beats, syms):
            w = {"N": 0.010, "A": 0.011, "V": 0.035, "F": 0.022}[s]
            a = {"N": 1.0, "A": 0.95, "V": 1.4, "F": 1.1}[s]
            sig += a * np.exp(-((tt - bt) ** 2) / (2 * w ** 2))
            sig += 0.25 * np.exp(-((tt - bt - 0.25) ** 2) / (2 * 0.04 ** 2))
        wfdb.wrsamp(rid, fs=fs, units=["mV"], sig_name=[lead], p_signal=sig[:, None],
                    fmt=["16"], write_dir=str(d))
        wfdb.wrann(rid, "atr", np.round(np.array(t_beats) * fs).astype(int), symbol=syms,
                   write_dir=str(d))


def write_cinc_record(d: Path, name: str, fs=500, dur=10, seed=0):
    """A CinC-2020-style PTB-XL record: .hea text header + .mat with key 'val'."""
    from scipy.io import savemat
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tt = np.arange(int(fs * dur)) / fs
    sig = 0.03 * rng.standard_normal(len(tt))
    for bt in np.arange(0.4, dur - 0.5, 0.8):
        sig += np.exp(-((tt - bt) ** 2) / (2 * 0.012 ** 2))
    leads = ["I", "II", "III"]
    raw = np.vstack([np.round(sig * 1000)] * 3).astype(np.int16)
    savemat(d / f"{name}.mat", {"val": raw})
    lines = [f"{name} 3 {fs} {len(tt)}"] + \
        [f"{name}.mat 16+24 1000/mV 16 0 0 0 0 {ld}" for ld in leads] + ["#Dx: 426783006"]
    (d / f"{name}.hea").write_text("\n".join(lines) + "\n")


def main():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg.training.epochs, cfg.training.patience, cfg.training.num_workers = 3, 99, 0
    cfg.training.batch_size, cfg.uncertainty.mc_samples = 64, 3
    dev = get_device()
    set_seed(0)
    tmp = Path(tempfile.mkdtemp())
    io = ResultsIO(tmp / "out")

    print("[rr] feature arithmetic")
    f = rr_features([0, 100, 200, 260, 400, 500], 100.0)
    ok("rr_premature", abs(f[3, 4] - 0.6) < 1e-6 and abs(f[3, 7] - 1.4 / 0.6) < 1e-5)
    ok("rr_edges_finite", np.isfinite(f).all() and f.shape == (6, N_RR))
    ok("rr_clipped", rr_features([0, 1, 1000], 100.0).max() <= 5.0)
    sc = RRScaler().fit(f)
    ok("rr_scaler_roundtrip", np.allclose(RRScaler.from_dict(sc.to_dict()).transform(f), sc.transform(f)))
    ok("append_rr_width", append_rr(np.zeros((6, 187)), f, sc).shape == (6, 187 + N_RR))

    print("[rr] loaders return the SAME beats with and without RR")
    mit = tmp / "data" / "mit-bih-arrhythmia-database-1.0.0"
    write_rr_db(mit, DS1 + DS2)
    a = load_annotated(mit, "mitdb", cfg, records=["101", "106"])
    b = load_annotated(mit, "mitdb", cfg, records=["101", "106"], with_rr=True)
    ok("annotated_waveform_identical", np.array_equal(a.X, b.X) and np.array_equal(a.y, b.y))
    ok("annotated_rr_shape", b.rr.shape == (len(b.y), N_RR) and a.rr is None)
    bs = load_annotated(mit, "mitdb", cfg, records=DS1[:6], with_rr=True)
    s_ratio = bs.rr[bs.y == 1, 4].mean()
    n_ratio = bs.rr[bs.y == 0, 4].mean()
    ok("rr_captures_prematurity", s_ratio < 0.8 < n_ratio,
       f"pre/avg: S {s_ratio:.2f} vs N {n_ratio:.2f}")
    sub = load_annotated(mit, "mitdb", cfg, records=["101"], max_beats_per_record=20, with_rr=True)
    sub0 = load_annotated(mit, "mitdb", cfg, records=["101"], max_beats_per_record=20)
    ok("subsample_identical_with_rr", np.array_equal(sub.X, sub0.X))
    ok("subsample_rr_uses_true_neighbours", np.allclose(np.sort(sub.rr[:, 3]), sub.rr[0, 3]))
    sig = np.zeros(5000)
    for t0 in range(200, 4800, 400):
        sig[t0:t0 + 5] = 1.0
    plain = preprocess_record_to_beats(sig, 500.0, cfg)
    with_rr = preprocess_record_to_beats(sig, 500.0, cfg, return_rr=True)
    ok("detector_beats_identical", isinstance(with_rr, tuple) and np.array_equal(plain, with_rr[0])
       and len(with_rr[1]) == len(plain))
    ptb = tmp / "data" / "ptbxl" / "WFDB"
    for i in range(3):
        write_cinc_record(ptb, f"HR0000{i}", seed=i)
    from src.data.ptbxl import load_ptbxl_ood
    info = {"format": "hea_mat", "dir": str(ptb)}
    o0 = load_ptbxl_ood(info, {}, cfg, max_records=3, beats_per_record=8)
    o1 = load_ptbxl_ood(info, {}, cfg, max_records=3, beats_per_record=8, with_rr=True)
    ok("ptbxl_identical_with_rr", np.array_equal(o0.X, o1.X) and o1.rr.shape == (len(o1.X), N_RR))
    ok("ptbxl_rr_is_0p8s", abs(np.median(o1.rr[:, 0]) - 0.8) < 0.03, f"{np.median(o1.rr[:, 0]):.3f}s")

    print("[discovery] PTB-XL is never confused with a beat-annotated database")
    from src.data.discovery import _ptbxl_hea_dir
    write_rr_db(tmp / "data" / "physionet" / "svdb", ["800", "801"], fs=128, lead="ECG1", dur=12)
    write_rr_db(tmp / "data" / "physionet" / "incart", ["I01"], fs=257, lead="II", dur=12)
    ok("ptbxl_dir_not_annotated_db", _ptbxl_hea_dir(tmp / "data") == ptb, str(_ptbxl_hea_dir(tmp / "data")))
    flat = tmp / "flat"
    write_rr_db(flat / "svdb", ["800"], fs=128, lead="ECG1", dur=12)
    ok("no_ptbxl_returns_none", _ptbxl_hea_dir(flat) is None)

    print("[model] RR fusion and focal loss")
    cfg_rr = R3.rr_cfg(cfg)
    for name in ("ResNet1D+RR", "Kachuee2018+RR"):
        m = build_model(name, cfg_rr)
        out = m(torch.rand(5, 187 + N_RR))
        ok(f"{name}_forward", out.shape == (5, 4))
        try:
            m(torch.rand(5, 187))
            ok(f"{name}_rejects_waveform_only", False)
        except ValueError:
            ok(f"{name}_rejects_waveform_only", True)
    m = build_model("ResNet1D+RR", R2.apply_hp(cfg_rr, dict(R2.DEFAULT_HP, dropout=0.5))).eval()
    x = torch.rand(8, 187 + N_RR)
    ok("rr_mc_stochastic", not torch.allclose(m(x, mc=True), m(x, mc=True)))
    ok("rr_eval_deterministic", torch.allclose(m(x), m(x)))
    feats = extract_features(m, x.numpy(), dev if dev.type == "cpu" else torch.device("cpu"))
    ok("rr_features_hook_fused", feats["features"].shape[1] == m.fc.in_features)
    lg, tg = torch.randn(64, 4), torch.randint(0, 4, (64,))
    ok("focal_gamma0_is_ce", torch.allclose(FocalLoss(gamma=0)(lg, tg),
                                            torch.nn.functional.cross_entropy(lg, tg), atol=1e-6))
    easy = torch.tensor([[8.0, 0, 0, 0]]); hard = torch.tensor([[0.0, 0, 0, 0]]); t0 = torch.tensor([0])
    ratio_focal = FocalLoss(gamma=2)(easy, t0) / FocalLoss(gamma=2)(hard, t0)
    ratio_ce = FocalLoss(gamma=0)(easy, t0) / FocalLoss(gamma=0)(hard, t0)
    ok("focal_downweights_easy", ratio_focal < ratio_ce)

    print("[39] DS1/DS2 with RR")
    ds_w, ds_rr, scaler, summ = R3.prepare_ds12_rr(cfg, io, tmp / "data", tmp / "pn",
                                                   allow_download=False, verbose=False)
    ok("ds12rr_ready", ds_rr is not None and ds_rr.X_train.shape[1] == 187 + N_RR)
    ok("ds12rr_same_beats", np.array_equal(ds_rr.X_test[:, :187], ds_w.X_test)
       and np.array_equal(ds_rr.y_test, ds_w.y_test))
    ok("ds12rr_scaler_train_only", np.allclose(scaler.mean, ds_rr.rr_raw["train"].mean(0), atol=1e-5))
    ok("ds12rr_scaled_train_zero_mean", np.abs(ds_rr.X_train[:, 187:].mean(0)).max() < 1e-3)
    cached = sorted((io.cache / "ds12").glob("*.npz"))[0]
    z = dict(np.load(cached)); z["X"] = z["X"] + 0.5
    np.savez_compressed(cached, **z)
    for c in (io.cache / "ds12_rr").glob(f"{cached.stem}.npz"):
        c.unlink()
    try:
        R3.prepare_ds12_rr(cfg, ResultsIO(io.root), tmp / "data", tmp / "pn",
                           allow_download=False, verbose=False)
        ok("ds12rr_refuses_mismatch", False)
    except RuntimeError:
        ok("ds12rr_refuses_mismatch", True)
    io = ResultsIO(tmp / "out_clean")
    ds_w, ds_rr, scaler, summ = R3.prepare_ds12_rr(cfg, io, tmp / "data", tmp / "pn",
                                                   allow_download=False, verbose=False)

    best_rr = R2.hpo_search(["ResNet1D+RR", "Kachuee2018+RR"], ds_rr, cfg_rr, io, dev, "ds12rr",
                            n_trials=2, epochs=3, patience=99, verbose=False)
    ok("rr_hpo", set(best_rr) == {"ResNet1D+RR", "Kachuee2018+RR"})
    c_rr = R2.apply_hp(cfg_rr, best_rr["ResNet1D+RR"]["hp"])
    import copy
    c_f = copy.deepcopy(c_rr); c_f.training.loss = "focal"
    cfg_ds = R2.ds12_cfg(cfg)
    wave_rows = R2.run_protocol([dict(model="ResNet1D", cfg=cfg_ds, seeds=[0, 1], tag="ds12_w",
                                      label="ResNet1D-DS12")], ds_w, io, dev, verbose=False)
    rr_rows = R2.run_protocol([
        dict(model="ResNet1D+RR", cfg=c_rr, seeds=[0, 1], tag="ds12rr", label="ResNet1D+RR-DS12"),
        dict(model="ResNet1D+RR", cfg=c_f, seeds=[0, 1], tag="ds12rrf", label="ResNet1D+RR+focal-DS12"),
        dict(model="Kachuee2018+RR", cfg=c_rr, seeds=[0, 1], tag="ds12rr", label="Kachuee2018+RR-DS12")],
        ds_rr, io, dev, verbose=False)
    ok("rr_rows", len(rr_rows) == 6)
    ok("focal_and_ce_are_distinct_runs",
       len({r["experiment_id"] for r in rr_rows if r["model"] == "ResNet1D+RR"}) == 4)
    all4 = wave_rows + rr_rows
    pc = R2.ds12_per_class(all4, io, table="round3_ds12_per_class")
    ok("rr_per_class_own_table", io.path("tables", "round3_ds12_per_class.csv").exists()
       and not io.path("tables", "round2_ds12_per_class.csv").exists() and "Se_S_mean" in pc)
    sel = R3.select_by_validation(rr_rows, io)
    v = R3.val_scores(rr_rows, io).groupby("label")["val_macro_f1"].mean()
    ok("selection_is_val_argmax", sel["selected"] == v.idxmax())
    ok("selection_ignores_test", "ds2_macro_f1_reported_not_used" in sel)
    cmp_ = R2.compare_arms(all4, [("ResNet1D+RR-DS12", "ResNet1D-DS12")], io, "round3_ds12_paired")
    ok("rr_vs_wave_paired", int(cmp_["n_seeds"].iloc[0]) == 2)

    nd = R3.null_rr(ds_rr)
    ok("null_control_zeroes_rr_only", np.all(nd.X_train[:, 187:] == 0)
       and np.array_equal(nd.X_train[:, :187], ds_rr.X_train[:, :187]) and np.any(ds_rr.X_train[:, 187:] != 0))
    nrows = R2.run_protocol([dict(model="ResNet1D+RR", cfg=c_rr, seeds=[0], tag="ds12rrnull",
                                  label="ResNet1D+RR-null-DS12")], nd, io, dev, verbose=False)
    ok("null_control_is_separate_run", nrows[0]["experiment_id"] not in
       {r["experiment_id"] for r in rr_rows})
    ok("null_not_a_selection_candidate", "ResNet1D+RR-null-DS12" not in R3.RR_LABELS)

    print("[40] external sets with RR, shift detection, classification")
    data_root = tmp / "data"
    write_rr_db(data_root / "incartdb", ["I01", "I02", "I03"], fs=257, lead="II", seed0=100)
    write_rr_db(data_root / "svdb-1.0.0", ["800", "801"], fs=128, lead="ECG1", seed0=200)
    data5 = make_synth_data(cfg, 400, 150, 200)
    ann = run_annotated_section(cfg, io, data5, [], dev, dbs=("incart", "svdb"),
                                search_root=str(data_root), allow_download=False,
                                run_benchmark=False, verbose=False, max_beats_per_record=40)
    ok("annotated_ok", set(ann["beat_sets"]) == {"incart", "svdb"})
    bsets, dsets, rep = R3.external_rr_sets(ann, cfg, io, scaler, 40, verbose=False)
    ok("ext_rr_sets", set(bsets) == {"incart", "svdb"} and dsets["incart"][0].shape[1] == 187 + N_RR)
    ref = ann["beat_sets"]["incart"]
    k = ref.y < 4
    ok("ext_rr_same_beats_as_section27", np.array_equal(bsets["incart"].X[:, :187], ref.X[k]))
    ok("ext_rr_no_mismatch", all(not r["records_skipped_for_mismatch"] for r in rep.values()
                                  if isinstance(r, dict)))
    d40 = run_detector_benchmark([dict(r, _cfg=c_f if "focal" in r["label"] else c_rr) for r in rr_rows],
                                 ds_rr, dsets, cfg_rr, io, dev, test_records=ds_rr.record_test,
                                 n_boot=20, table_prefix="round3_detector_benchmark_rr")
    ok("rr_detector_complete", bool(d40.attrs.get("complete")))
    cfgs = {"ResNet1D+RR-DS12": c_rr, "ResNet1D+RR+focal-DS12": c_f, "Kachuee2018+RR-DS12": c_rr}
    ec = R2.external_classification(rr_rows, lambda r: cfgs[r["label"]], bsets, io, dev,
                                    mc_samples=3, table="round3_external_classification")
    ok("rr_external_classification", len(ec) == 12 and ec["macro_f1_NSVF"].between(0, 1).all())

    print("[41] preprocessing control")
    main_rows = R2.run_protocol([dict(model="ECGNet", cfg=cfg, seeds=[0], tag="", label="ECGNet")],
                                data5, io, dev, verbose=False)
    pc = R3.preprocessing_control(main_rows, data5, cfg, io, dev, per_record=30, n_boot=20)
    ok("control_complete", pc["status"] == "COMPLETE" and pc["n_records"] == 44)
    ok("control_tables", io.path("tables", "round3_preprocessing_control_raw.csv").exists()
       and len(pc["distance"]) == 2)
    empty_io = ResultsIO(tmp / "empty")
    ok("control_skips_without_ds12",
       R3.preprocessing_control(main_rows, data5, cfg, empty_io, dev)["status"] == "SKIPPED")

    print("[cov] new coverage items are never DONE without their section")
    from experiments.coverage import assess
    items = {i["id"]: i["status"] for i in assess(io.results)[0]}
    ok("cov_rr_not_done_without_section", items["Protocol+RR"] != "DONE")
    ok("cov_control_not_done_without_section", items["Control"] != "DONE")

    print(f"\nALL {len(OK)} ROUND-3 CHECKS PASSED")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"({time.time() - t0:.0f} s)")
