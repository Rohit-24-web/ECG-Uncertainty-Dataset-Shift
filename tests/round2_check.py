"""Checks for Part III (sections 32-38) on SYNTHETIC data only.

A synthetic MIT-BIH-format WFDB database with the 44 DS1/DS2 record names is written so
the real inter-patient loader runs end to end. Nothing here touches real MIT-BIH, INCART,
SVDB or PTB-XL, and nothing here validates any reported number.

    python tests/round2_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import round2 as R2
from experiments.revision_detectors import run_detector_benchmark
from experiments.run_experiment import BudgetExceeded
from src.data.beat_annotated import DS1, DS2, load_annotated
from src.models.architectures import build_model
from src.utils import ResultsIO, get_device, load_config, set_seed
from tests.sanity_check import make_synth_data, synth_dataset

OK = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    OK.append(name)
    print(f"  PASS  {name} {detail}")


def write_mitdb(d: Path, ids, fs=360, dur=40, lead="MLII"):
    """Synthetic WFDB records with N / A (S) / V / F beats whose mix varies by record."""
    import wfdb
    d.mkdir(parents=True, exist_ok=True)
    for j, rid in enumerate(ids):
        rng = np.random.default_rng(j)
        t = np.arange(fs * dur) / fs
        beats = np.arange(0.6, dur - 1, 0.75) + rng.normal(0, 0.01, len(np.arange(0.6, dur - 1, 0.75)))
        p = np.array([0.7, 0.1 + 0.05 * (j % 3), 0.12, 0.03 + 0.02 * (j % 2)])
        sym = rng.choice(["N", "A", "V", "F"], size=len(beats), p=p / p.sum())
        sig = 0.02 * rng.standard_normal(len(t))
        for bt, s in zip(beats, sym):
            w = {"N": 0.010, "A": 0.010, "V": 0.035, "F": 0.022}[s]
            a = {"N": 1.0, "A": 0.8, "V": 1.4, "F": 1.1}[s]
            sig += a * np.exp(-((t - bt) ** 2) / (2 * w ** 2))
            sig += 0.25 * np.exp(-((t - bt - (0.18 if s == "A" else 0.25)) ** 2) / (2 * 0.04 ** 2))
        wfdb.wrsamp(rid, fs=fs, units=["mV"], sig_name=[lead], p_signal=sig[:, None],
                    fmt=["16"], write_dir=str(d))
        wfdb.wrann(rid, "atr", np.round(beats * fs).astype(int), symbol=list(sym),
                   write_dir=str(d))


def main():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg.training.epochs, cfg.training.patience, cfg.training.num_workers = 2, 99, 0
    cfg.training.batch_size, cfg.uncertainty.mc_samples = 64, 3
    dev = get_device()
    set_seed(0)
    tmp = Path(tempfile.mkdtemp())
    io = ResultsIO(tmp / "out")
    data = make_synth_data(cfg, 700, 200, 250)
    X_ext, _ = synth_dataset(150, 187, seed=7, shift=0.5)
    rec_ext = np.repeat(np.arange(15), 10).astype(str)

    print("[1] published baselines and trial grid")
    for m in R2.PUBLISHED:
        out = build_model(m, cfg)(torch.rand(3, 187))
        ok(f"{m}_forward", out.shape == (3, 5))
    g = R2.trial_grid("ECGNet", 6)
    ok("grid_default_first", g[0] == R2.DEFAULT_HP)
    ok("grid_distinct", len({R2.hp_key(h) for h in g}) == 6)
    ok("grid_deterministic", g == R2.trial_grid("ECGNet", 6))
    ok("grid_no_dropout_search_for_published",
       len({h["dropout"] for h in R2.trial_grid("Kachuee2018", 10)}) == 1)

    print("[32] hyper-parameter search")
    best = R2.hpo_search(["ECGNet", "Kachuee2018"], data, cfg, io, dev, "intra", n_trials=3,
                         epochs=2, patience=99, verbose=False)
    ok("hpo_best_all_models", set(best) == {"ECGNet", "Kachuee2018"})
    ok("hpo_trials_csv", len(__import__("pandas").read_csv(io.path("tables", "hpo_intra_trials.csv"))) == 6)
    t0 = time.time()
    R2.hpo_search(["ECGNet", "Kachuee2018"], data, cfg, io, dev, "intra", n_trials=3, epochs=2,
                  patience=99, verbose=False)
    ok("hpo_resume_no_retraining", time.time() - t0 < 3, f"{time.time() - t0:.2f}s")
    try:
        R2.hpo_search(["ECGNet"], data, cfg, io, dev, "intra", n_trials=4, epochs=2,
                      deadline=time.time() - 1, verbose=False)
        ok("hpo_deadline_raises", False)
    except BudgetExceeded:
        ok("hpo_deadline_raises", True)
    ok("hpo_best_saved_on_deadline", io.path("logs", "hpo_intra_best.json").exists())

    print("[33] tuned / published arms, paired comparison")
    hp = best["ECGNet"]["hp"]
    arms = [dict(model="ECGNet", cfg=cfg, seeds=[0, 1], tag="", label="ECGNet"),
            dict(model="ECGNet", cfg=R2.apply_hp(cfg, hp), seeds=[0, 1], tag=f"tuned_{R2.hp_key(hp)}",
                 label="ECGNet-tuned"),
            dict(model="Kachuee2018", cfg=cfg, seeds=[0, 1], tag="", label="Kachuee2018"),
            dict(model="Kachuee2018", cfg=R2.kachuee_published_cfg(cfg, len(data.y_train)),
                 seeds=[0, 1], tag="pubprot", label="Kachuee2018-published-protocol")]
    rows = R2.run_protocol(arms, data, io, dev, X_ood=X_ext, verbose=False)
    ok("arms_rows", len(rows) == 8 and {r["label"] for r in rows} == {a["label"] for a in arms})
    s = R2.summarise(rows, io, "round2_intra_summary")
    ok("summary_per_label", len(s) == 4)
    c = R2.compare_arms(rows, [("ECGNet-tuned", "ECGNet"), ("ECGNet", "Kachuee2018")], io,
                        "round2_intra_paired")
    ok("paired_has_holm", "holm_p" in c.columns and c["n_seeds"].min() == 2)
    t0 = time.time()
    R2.run_protocol(arms, data, io, dev, X_ood=X_ext, verbose=False)
    ok("arms_resume_skip", time.time() - t0 < 5, f"{time.time() - t0:.2f}s")

    print("[34] SNGP")
    sn = R2.run_protocol([dict(model="SNGP_ResNet1D", cfg=cfg, seeds=[0, 1], tag="sngp",
                               label="SNGP-ResNet1D")], data, io, dev, X_ood=X_ext, verbose=False)
    res = io.load_json("logs", f"{sn[0]['experiment_id']}_result.json")
    ok("sngp_covariance_fitted", res["covariance_fitted"])
    ck = torch.load(io.checkpoint_path(sn[0]["experiment_id"]).with_suffix(".best.pt"),
                    map_location="cpu", weights_only=False)
    cov = [v for k, v in ck["model_state"].items() if k.endswith("gp.cov")][0]
    cov = cov.detach().cpu()        # GPU runs save it on cuda; compare on the CPU
    ok("sngp_cov_saved_not_identity", not torch.allclose(cov, torch.eye(cov.shape[0])))
    ok("sngp_ood_both_scores", "detection_variance" in (res["ood"] or {}))
    ext = {"EXT": (X_ext, None, rec_ext)}
    sd = R2.sngp_detection(sn, data, ext, cfg, io, dev, n_boot=20)
    ok("sngp_detection_rows", len(sd) == 4 and set(sd["detector"]) == {"sngp_entropy", "sngp_variance"})

    print("[35] detector benchmark with labels, own table, per-row config")
    new_ck = [dict(r, _cfg=(R2.apply_hp(cfg, hp) if r["label"] == "ECGNet-tuned" else
                             R2.kachuee_published_cfg(cfg, len(data.y_train))
                             if r["label"].endswith("protocol") else cfg))
              for r in rows if r["label"] != "ECGNet"]
    d = run_detector_benchmark(new_ck, data, ext, cfg, io, dev, n_boot=20,
                               table_prefix="round2_detector_benchmark_intra")
    ok("bench_labels_kept", {"ECGNet-tuned", "Kachuee2018", "Kachuee2018-published-protocol"}
       <= set(d["model"]))
    ok("bench_own_table", io.path("tables", "round2_detector_benchmark_intra_summary.csv").exists()
       and not io.path("tables", "revision_detector_benchmark_raw.csv").exists())

    print("[36] DS1/DS2 from a synthetic raw MIT-BIH")
    data_root = tmp / "data"
    write_mitdb(data_root / "mit-bih-arrhythmia-database-1.0.0", DS1 + DS2)
    cfg_ds = R2.ds12_cfg(cfg)
    ds, summ = R2.prepare_ds12(cfg, io, data_root, tmp / "physionet", allow_download=False,
                               verbose=False)
    ok("ds12_ready", ds is not None and summ["status"] == "READY", str(summ.get("status")))
    ok("ds12_patient_independent", ds.split_info.patient_independent)
    sets = {k: set(summ[f"{k}_records"]) for k in ("train", "val", "test")}
    ok("ds12_no_record_overlap", not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                                      or sets["val"] & sets["test"]))
    ok("ds12_test_is_DS2", sets["test"] == set(DS2) and sets["train"] | sets["val"] == set(DS1))
    ok("ds12_four_classes", ds.y_train.max() <= 3 and set(np.unique(ds.y_test)) <= {0, 1, 2, 3})
    ok("ds12_record_ids_for_bootstrap", len(ds.record_test) == len(ds.y_test))
    ds_b, _ = R2.prepare_ds12(cfg, io, data_root, tmp / "physionet", allow_download=False,
                              verbose=False)
    ok("ds12_cache_identical", np.array_equal(ds_b.X_test, ds.X_test))
    miss_root = tmp / "partial"
    write_mitdb(miss_root / "mitdb", DS1[:3], dur=10)
    none, s2 = R2.prepare_ds12(cfg, ResultsIO(tmp / "out2"), miss_root, tmp / "pn2",
                               allow_download=False, verbose=False)
    ok("ds12_missing_records_unavailable", none is None and len(s2["missing_records"]) == 41)

    best_ds = R2.hpo_search(["ECGNet"], ds, cfg_ds, io, dev, "ds12", n_trials=2, epochs=2,
                            patience=99, verbose=False)
    c_ds = R2.apply_hp(cfg_ds, best_ds["ECGNet"]["hp"])
    ds_rows = R2.run_protocol([
        dict(model="ECGNet", cfg=c_ds, seeds=[0, 1], tag="ds12_x", label="ECGNet-DS12"),
        dict(model="Acharya2017", cfg=cfg_ds, seeds=[0, 1], tag="ds12_x", label="Acharya2017-DS12"),
        dict(model="SNGP_ResNet1D", cfg=cfg_ds, seeds=[0], tag="ds12_sngp", label="SNGP-ResNet1D-DS12")],
        ds, io, dev, X_ood=X_ext, verbose=False)
    res = io.load_json("logs", f"{ds_rows[0]['experiment_id']}_result.json")
    ok("ds12_metrics_4class", set(res["test_metrics"]["per_class"]) == set(R2.DS_CLASSES))
    pc = R2.ds12_per_class(ds_rows, io)
    ok("ds12_per_class_table", {"Se_S_mean", "PPV_V_mean"} <= set(pc.columns))
    iv = R2.intra_vs_inter(rows, ds_rows, io)
    ok("intra_vs_inter_both_protocols", iv["protocol"].nunique() == 2)

    print("[37] detector benchmark for inter-patient models")
    beats = load_annotated(data_root / "mit-bih-arrhythmia-database-1.0.0", "mitdb", cfg,
                           records=DS2[:4])
    k = beats.y < 4
    ext4 = {"EXTA": (beats.X[k], beats.y[k], beats.record[k])}
    plain = [dict(r, _cfg=c_ds if r["label"] == "ECGNet-DS12" else cfg_ds)
             for r in ds_rows if r["model"] != "SNGP_ResNet1D"]
    d37 = run_detector_benchmark(plain, ds, ext4, cfg_ds, io, dev, test_records=ds.record_test,
                                 n_boot=20, table_prefix="round2_detector_benchmark_ds12")
    ok("ds12_bench_complete", d37.attrs.get("complete") and
       {"ECGNet-DS12", "Acharya2017-DS12"} <= set(d37["model"]))
    ok("ds12_bench_beat_labels", (d37["external_labels"] == "beat annotations").all())

    print("[38] all-class external classification and pseudo-label error")
    from src.data.beat_annotated import BeatSet
    bsets = {"EXTA": beats}
    cfgs = {"ECGNet": cfg, "ECGNet-tuned": R2.apply_hp(cfg, hp), "Kachuee2018": cfg,
            "Kachuee2018-published-protocol": R2.kachuee_published_cfg(cfg, len(data.y_train)),
            "ECGNet-DS12": c_ds, "Acharya2017-DS12": cfg_ds, "SNGP-ResNet1D-DS12": cfg_ds,
            "SNGP-ResNet1D": cfg}
    allrows = rows + sn + ds_rows
    ec = R2.external_classification(allrows, lambda r: cfgs[r["label"]], bsets, io, dev, mc_samples=3)
    ok("ext_all_rows", len(ec) == len(allrows), f"{len(ec)} of {len(allrows)}")
    ok("ext_q_excluded_and_aami", {"Se_S", "PPV_V", "macro_f1_NSVF", "acc_at_cov90"} <= set(ec.columns))
    ok("ext_summary_file", io.path("tables", "round2_external_classification_summary.csv").exists())
    n0 = len(ec)
    ec2 = R2.external_classification(allrows, lambda r: cfgs[r["label"]], bsets, io, dev, mc_samples=3)
    ok("ext_resume_no_duplicates", len(ec2) == n0)
    pe = R2.pseudo_label_error(bsets, io)
    ok("pseudolabel_table", len(pe) == 3 and pe["mislabel_rate"].between(0, 1).all())

    print("[status] sections record failures and keep going")
    with R2.section(io, "x_ok") as s:
        pass
    with R2.section(io, "x_fail") as s:
        raise ValueError("boom")
    with R2.section(io, "x_budget") as s:
        raise BudgetExceeded("run 3")
    with R2.section(io, "x_skip") as s:
        s.skipped("no data")
    st = R2.section_status(io)
    ok("status_values", [st[k]["status"] for k in ("x_ok", "x_fail", "x_budget", "x_skip")]
       == ["COMPLETE", "FAILED", "PARTIAL", "SKIPPED"])
    ok("status_traceback_kept", "ValueError" in st["x_fail"].get("traceback", ""))

    print("[cov] coverage marks a FAILED section as FAILED, never DONE")
    from experiments.coverage import assess
    (io.path("logs", "round2_sections.json")).write_text(json.dumps(
        {"36_ds12": {"status": "FAILED"}, "37_detectors_ds12": {"status": "COMPLETE"}}))
    items = {i["id"]: i["status"] for i in assess(io.results)[0]}
    ok("cov_protocol_failed", items["Protocol"] == "FAILED")
    ok("cov_r44_not_done_without_section", items["R4.4"] != "DONE")

    print(f"\nALL {len(OK)} ROUND-2 CHECKS PASSED")


if __name__ == "__main__":
    main()
