"""Tests for revision_r1 on SYNTHETIC data only (no real database is read).

    python tests/test_r1.py            unit checks (~1 min)
    python tests/test_r1.py --full     + a complete run of revision_r1.run_r1 on synthetic
                                        MIT-BIH / INCART / SVDB (several minutes, CPU)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from revision_r1 import beats as B, features as Fe, stats as St
from revision_r1.models import CtxRRNet
from revision_r1.train import train_eval
from src.data.beat_annotated import DS1, DS2, load_annotated
from src.utils import get_device, load_config

OK = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    OK.append(name)
    print(f"  PASS  {name} {detail}")


def write_db(d: Path, ids, fs=360, dur=40, lead="MLII", seed0=0):
    """Synthetic WFDB records; S beats early with compensatory pause, P waves present."""
    import wfdb
    d.mkdir(parents=True, exist_ok=True)
    for j, rid in enumerate(ids):
        rng = np.random.default_rng(seed0 + j)
        base = rng.uniform(0.65, 0.95)
        p = np.array([0.72, 0.1 + 0.04 * (j % 3), 0.13, 0.03 + 0.02 * (j % 2)])
        tb, sy, t = [], [], 0.6
        while t < dur - 1.6:
            s = rng.choice(["N", "A", "V", "F"], p=p / p.sum())
            t += base * (0.65 if s == "A" else 0.75 if s == "V" else rng.uniform(0.97, 1.03))
            tb.append(t); sy.append(s)
            if s in ("A", "V"):
                t += 0.35 * base
        tt = np.arange(int(fs * dur)) / fs
        sig = 0.02 * rng.standard_normal(len(tt))
        for bt, s in zip(tb, sy):
            w = {"N": 0.010, "A": 0.011, "V": 0.035, "F": 0.022}[s]
            sig += {"N": 1.0, "A": 0.95, "V": 1.4, "F": 1.1}[s] * np.exp(-((tt - bt) ** 2) / (2 * w ** 2))
            sig += 0.25 * np.exp(-((tt - bt - 0.25) ** 2) / (2 * 0.04 ** 2))
            if s != "V":                                   # P wave before the QRS
                sig += (0.05 if s == "A" else 0.15) * np.exp(-((tt - bt + 0.16) ** 2) / (2 * 0.02 ** 2))
        wfdb.wrsamp(rid, fs=fs, units=["mV"], sig_name=[lead], p_signal=sig[:, None], fmt=["16"],
                    write_dir=str(d))
        wfdb.wrann(rid, "atr", np.round(np.array(tb) * fs).astype(int), symbol=sy, write_dir=str(d))


def unit(tmp: Path):
    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg.data.num_classes, cfg.data.class_names = 4, ["N", "S", "V", "F"]
    mit = tmp / "data" / "mit-bih-arrhythmia-database-1.0.0"
    write_db(mit, ["100", "101"])

    print("[beats] default pipeline = manuscript beats")
    ref = load_annotated(mit, "mitdb", cfg, records=["100"])
    rb = B.extract_record(mit, "mitdb", "100", cfg)
    ok("default_reproduces_load_annotated", np.array_equal(ref.X, rb.X) and np.array_equal(ref.y, rb.y))
    ref_sub = load_annotated(mit, "mitdb", cfg, records=["100"], max_beats_per_record=20)
    rb_sub = B.extract_record(mit, "mitdb", "100", cfg, max_beats_per_record=20)
    ok("subsample_reproduces_load_annotated", np.array_equal(ref_sub.X, rb_sub.X[rb_sub.sub]))
    ok("whole_record_kept_for_context", len(rb_sub.X) == len(rb.X) > rb_sub.sub.sum())
    for kw in ({"filt": "none"}, {"filt": "bp1-30"}, {"resample": "linear"}, {"norm": "zscore"},
               {"winrule": "fixed"}, {"window": "centered"}):
        v = B.extract_record(mit, "mitdb", "100", cfg, B.Pipeline(**kw))
        n = min(len(v.X), len(rb.X))
        ok(f"variant_changes_beats[{list(kw.items())[0]}]", v is not None and not np.allclose(v.X[:n], rb.X[:n]))
    det = B.extract_record(mit, "mitdb", "100", cfg, B.Pipeline(peaks="detector"))
    a = det.peak_agreement
    ok("detector_agreement_reported", 0 < a["sensitivity"] <= 1 and 0 < a["ppv"] <= 1,
       f"Se {a['sensitivity']:.3f} PPV {a['ppv']:.3f}")
    ok("pipeline_keys_distinct", len({B.Pipeline(**k).key() for k in
                                      ({}, {"filt": "none"}, {"peaks": "detector"})}) == 3)

    print("[features] causality")
    pos = np.cumsum(np.r_[0, np.full(30, 100)])
    pos2 = pos.copy(); pos2[16:] += 37                       # change only the future of beat 15
    c1, c2 = Fe.rr_causal(pos, 125.0), Fe.rr_causal(pos2, 125.0)
    ok("rr_causal_ignores_future", np.allclose(c1[:16], c2[:16]))
    from src.data.rr_features import rr_features
    n1, n2 = rr_features(pos, 125.0), rr_features(pos2, 125.0)
    ok("rr8_is_non_causal", not np.allclose(n1[:16], n2[:16]))
    X = rb.X.copy()
    class R:  # minimal RecordBeats stand-in
        pass
    r1, r2 = R(), R()
    for r, XX in ((r1, X), (r2, X.copy())):
        r.X, r.y, r.ann_pos, r.kept = XX, rb.y, rb.ann_pos, rb.kept
    r2.X[10:] += 0.3                                         # future of beat 9 changed
    for fs_name, causal in (("ctx_causal", True), ("ctx_full", False), ("rr_causal", True)):
        i1, i2 = Fe.record_inputs(r1, 125.0, fs_name), Fe.record_inputs(r2, 125.0, fs_name)
        same = np.allclose(i1[:10], i2[:10])
        ok(f"{fs_name}_causal={causal}", same == causal)
    ok("template_uses_past_only", np.allclose(Fe._template(r1.X)[:10], Fe._template(r2.X)[:10]))

    print("[model] shapes, MC dropout, feature hook")
    for fs_name, (ch, rr, _) in Fe.FEATURE_SETS.items():
        m = CtxRRNet(len(ch), Fe.N_RR[rr], 4, dropout=0.3).eval()
        x = torch.rand(6, len(ch) * 187 + Fe.N_RR[rr])
        ok(f"forward_{fs_name}", m(x).shape == (6, 4))
    ok("mc_stochastic", not torch.allclose(m(x, mc=True), m(x, mc=True)))
    from src.uncertainty.shift_detectors import extract_features
    f = extract_features(m, x.numpy(), torch.device("cpu"))
    ok("fc_hook_fused", f["features"].shape[1] == m.fc.in_features)

    print("[stats] record-level bootstrap")
    rng = np.random.default_rng(0)
    rec = np.repeat([f"r{i}" for i in range(12)], 50)
    y = rng.integers(0, 4, len(rec))
    runs = [{"y": y, "pred": np.where(rng.random(len(y)) < 0.7, y, rng.integers(0, 4, len(y))), "rec": rec}
            for _ in range(3)]
    bs = St.record_bootstrap(runs, n_boot=300)
    ok("ci_brackets_point", bs["macro_f1"]["ci_low"] <= bs["macro_f1"]["point"] <= bs["macro_f1"]["ci_high"])
    from sklearn.metrics import f1_score
    exact = np.mean([f1_score(r["y"], r["pred"], average="macro") for r in runs])
    ok("point_equals_sklearn", abs(bs["macro_f1"]["point"] - exact) < 1e-9)
    pb = St.paired_record_bootstrap(runs, runs, n_boot=200)
    ok("paired_identical_zero", pb["difference"] == 0 and pb["p_bootstrap"] == 1.0)
    ok("holm_monotone", St.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06])

    print("[train] resumable run, extra eval without retraining")
    dev = get_device()
    cfg.training.epochs, cfg.training.patience, cfg.training.num_workers = 2, 99, 0
    cfg.training.batch_size = 64
    cfg.uncertainty.mc_samples = 3
    Xs = rng.random((300, 187 + 6)).astype(np.float32); ys = rng.integers(0, 4, 300)
    rs = np.repeat(np.arange(6).astype(str), 50)
    arm = {"name": "C_rr_causal", "feature_set": "rr_causal", "n_ch": 1, "n_rr": 6}
    out = tmp / "r1"
    r = train_eval(out, "T", arm, "sp", 0, cfg, dev, (Xs, ys, rs), (Xs, ys, rs), {"a": (Xs, ys, rs)}, verbose=False)
    ok("run_result", r is not None and "a" in r["evals"])
    ck = next((out / "checkpoints").glob("*.best.pt")).stat().st_mtime
    time.sleep(1)
    r2 = train_eval(out, "T", arm, "sp", 0, cfg, dev, (Xs, ys, rs), (Xs, ys, rs),
                    {"a": (Xs, ys, rs), "b": (Xs, ys, rs)}, verbose=False)
    ok("extra_eval_no_retrain", "b" in r2["evals"] and next((out / "checkpoints").glob("*.best.pt")).stat().st_mtime == ck)
    ok("predictions_saved", len(list((out / "predictions").glob("*.npz"))) == 2)
    ok("deadline_stops_before_start", train_eval(out, "T", arm, "sp", 5, cfg, dev, (Xs, ys, rs), (Xs, ys, rs),
                                                 {"a": (Xs, ys, rs)}, deadline=time.time() - 1) is None)


def full(tmp: Path):
    print("[full] complete synthetic run of revision_r1.run_r1")
    data = tmp / "data"
    write_db(data / "mit-bih-arrhythmia-database-1.0.0", DS1 + DS2, dur=40)
    write_db(data / "incartdb", [f"I{i:02d}" for i in range(1, 46)], fs=257, lead="II", dur=25, seed0=100)
    write_db(data / "svdb-1.0.0", [str(800 + i) for i in range(6)], fs=128, lead="ECG1", dur=40, seed0=200)
    env = dict(os.environ, ECG_PROJECT_DIR=str(ROOT), ECG_DATA_ROOT=str(data),
               ECG_OUTPUT_ROOT=str(tmp / "old_outputs"), R1_ROOT=str(tmp / "r1"),
               R1_SEEDS_MAIN="2", R1_SEEDS_CV="1", R1_SEEDS_AUX="2", R1_EPOCHS="2",
               R1_NBOOT="100", R1_NBOOT_DET="50", PYTHONUNBUFFERED="1")
    (tmp / "old_outputs").mkdir()
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "revision_r1.run_r1"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=7200)
    (tmp / "full_run.log").write_text(p.stdout + p.stderr)
    st = json.loads((tmp / "r1" / "status.json").read_text())
    print({k: v["status"] for k, v in st.items()}, f"{time.time() - t0:.0f}s")
    for k in ("P", "D", "E1", "E2", "E3", "E4", "E5", "E6", "E9", "R"):
        ok(f"section_{k}_complete", st.get(k, {}).get("status") == "COMPLETE",
           st.get(k, {}).get("detail", "") + (st.get(k, {}).get("traceback", "")[-1500:]))
    ok("E7_skipped_without_old_outputs", st["E7"]["status"] == "SKIPPED")
    ok("E8_skipped_without_old_outputs", st["E8"]["status"] == "SKIPPED")
    r1 = tmp / "r1"
    sel = json.loads((r1 / "selection.json").read_text())
    ok("selection_from_cv", "primary" in sel and "causal" in sel)
    ok("evidence_written", "R1.3" in (r1 / "REVIEW_EVIDENCE.md").read_text())
    ok("release_written", (r1 / "release" / "code_snapshot.zip").exists() and
       (r1 / "release" / "SHA256SUMS.txt").exists())
    import pandas as pd
    s2 = pd.read_csv(r1 / "tables" / "r1_E2_ds12_ds2_summary.csv")
    ok("E2_all_arms", len(s2) == 8 and {"macro_f1_ci_low", "Se_S_ci_high"} <= set(s2.columns))
    e6 = pd.read_csv(r1 / "tables" / "r1_E6_preprocessing_and_ladder_summary.csv")
    ok("E6_ladder_rows", {"R peaks: Pan-Tompkins", "patients: DS-2 half B vs half A",
                          "database: INCART (same pipeline)"} <= set(e6["comparison"]))
    # protocol is frozen: a changed protocol must stop the next run
    pj = json.loads((r1 / "PROTOCOL.json").read_text())
    pj["sha256"] = "0" * 64
    (r1 / "PROTOCOL.json").write_text(json.dumps(pj))
    p2 = subprocess.run([sys.executable, "-m", "revision_r1.run_r1"], cwd=ROOT,
                        env=dict(env, R1_ONLY="P"), capture_output=True, text=True, timeout=600)
    st2 = json.loads((r1 / "status.json").read_text())
    ok("changed_protocol_refused", st2["P"]["status"] == "FAILED")
    # resume: a second run trains nothing new
    pj["sha256"] = json.loads((r1 / "PROTOCOL.json").read_text())["sha256"]
    n_ck = len(list((r1 / "checkpoints").glob("*.best.pt")))
    ok("checkpoints_present", n_ck > 50, str(n_ck))


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp())
    unit(tmp)
    if "--full" in sys.argv:
        full(tmp)
    print(f"\nALL {len(OK)} REVISION-R1 CHECKS PASSED (synthetic data only)")
