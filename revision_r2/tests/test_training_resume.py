"""Fingerprints, interrupted-run recovery, no duplicate training, R1 checkpoint checks."""
import json

import numpy as np
import pytest
import torch

from ecg_r2.features import Bundle
from ecg_r2.training import (FingerprintMismatch, GracefulStop, arm_spec, build_model, prepare,
                             reuse_r1_model, r1_run_id, run_fingerprint, run_id_of, train_eval)


def _bundle(n, seed, recs, n_cols=187, n_rr=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(4, n, p=[0.6, 0.15, 0.15, 0.1])
    X = rng.random((n, n_cols + n_rr)).astype(np.float32)
    X[:, 0] += y                                           # learnable signal
    rec = np.array([recs[i % len(recs)] for i in range(n)])
    return Bundle(X, y, np.array([f"mitdb|{r}|{i}|{i}" for i, r in enumerate(rec)]), rec,
                  np.array([f"mitdb_p{r}" for r in rec]), np.full(n, "mitdb"))


def _cfg(cfg_smoke, epochs=3):
    import copy
    c = copy.deepcopy(cfg_smoke)
    c.training.epochs, c.training.patience, c.training.batch_size = epochs, 99, 64
    c.uncertainty.mc_samples = 3
    return c


def test_fingerprint_identity(cfg_smoke):
    arm = arm_spec("C_rr_causal")
    a = run_fingerprint(arm, [{"db": "mitdb", "records": ["101"]}], [], cfg_smoke, 0)
    b = run_fingerprint(arm, [{"db": "mitdb", "records": ["101"]}], [], cfg_smoke, 1)
    c = run_fingerprint(arm, [{"db": "mitdb", "records": ["106"]}], [], cfg_smoke, 0)
    assert len({run_id_of("C", a), run_id_of("C", b), run_id_of("C", c)}) == 3
    assert run_id_of("C", a) == run_id_of("C", run_fingerprint(arm, [{"db": "mitdb", "records": ["101"]}], [], cfg_smoke, 0))


def test_interrupted_run_resumes_and_never_retrains(tmp_path, cfg_smoke):
    cfg = _cfg(cfg_smoke)
    arm = arm_spec("A_wave")
    tr, va = _bundle(300, 0, ["101", "106"]), _bundle(120, 1, ["114"])
    ev = {"test": _bundle(100, 2, ["100"])}
    dev = torch.device("cpu")
    calls = {"n": 0}

    def stop_after_first_epoch():
        calls["n"] += 1
        return calls["n"] == 1
    with pytest.raises(GracefulStop):
        train_eval(tmp_path, arm, tr, va, ev, 0, cfg, dev, ["tr"], ["va"], ["T"], stop_check=stop_after_first_epoch)
    run_dir = next((tmp_path / "runs").iterdir())
    ck = torch.load(run_dir / "checkpoint.pt", weights_only=False)
    assert ck["epoch"] == 0 and (run_dir / "checkpoint.best.pt").exists()
    assert not (run_dir / "train_log.json").exists()
    res = train_eval(tmp_path, arm, tr, va, ev, 0, cfg, dev, ["tr"], ["va"], ["T"])
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["resumed_from_epoch"] == 1 and meta["n_training_sessions"] == 2
    hist = json.loads((run_dir / "train_log.json").read_text())["history"]
    assert [h["epoch"] for h in hist] == [0, 1, 2]
    mtime = (run_dir / "checkpoint.best.pt").stat().st_mtime
    res2 = train_eval(tmp_path, arm, tr, va, ev, 0, cfg, dev, ["tr"], ["va"], ["T2"])
    meta2 = json.loads((run_dir / "meta.json").read_text())
    assert meta2["n_training_sessions"] == 2 and (run_dir / "checkpoint.best.pt").stat().st_mtime == mtime
    assert res2["run_id"] == res["run_id"] and set(meta2["experiments"]) == {"T", "T2"}
    z = np.load(tmp_path / "predictions" / f"{res['run_id']}__test.npz", allow_pickle=False)
    assert np.allclose(z["probs"].sum(1), 1, atol=1e-5)
    assert z["beat_id"].tolist() == ev["test"].beat_id.tolist() and z["class_order"].tolist() == list("NSVF")


def test_fingerprint_collision_refused_and_leakage_refused(tmp_path, cfg_smoke):
    cfg = _cfg(cfg_smoke, epochs=1)
    arm = arm_spec("A_wave")
    tr, va = _bundle(200, 0, ["101"]), _bundle(80, 1, ["114"])
    res = train_eval(tmp_path, arm, tr, va, {}, 0, cfg, torch.device("cpu"), ["tr"], ["va"], ["T"])
    fp = tmp_path / "runs" / res["run_id"] / "fingerprint.json"
    d = json.loads(fp.read_text()); d["sha256"] = "0" * 64
    fp.write_text(json.dumps(d))
    with pytest.raises(FingerprintMismatch):
        train_eval(tmp_path, arm, tr, va, {}, 0, cfg, torch.device("cpu"), ["tr"], ["va"], ["T"])
    from ecg_r2.integrity import IntegrityError
    with pytest.raises(IntegrityError):
        train_eval(tmp_path, arm, tr, va, {"leak": _bundle(50, 3, ["101"])}, 1, cfg,
                   torch.device("cpu"), ["tr"], ["va"], ["T"])


def test_scaler_is_fitted_on_training_rows_only():
    arm = arm_spec("C_rr_causal")
    tr = _bundle(200, 0, ["101"], n_rr=6)
    va = _bundle(50, 1, ["114"], n_rr=6)
    e1 = _bundle(80, 2, ["100"], n_rr=6)
    e2 = Bundle(e1.X * 100 + 7, e1.y, e1.beat_id, e1.record, e1.patient, e1.db)
    _, _, _, s1 = prepare(arm, tr, va, {"e": e1}, 0, 187)
    _, _, _, s2 = prepare(arm, tr, va, {"e": e2}, 0, 187)
    assert np.allclose(s1.st.mean, s2.st.mean) and s1.fit_records == ["101"]
    assert np.allclose(s1.st.mean, tr.X[:, 187:].mean(0))


def test_r1_checkpoint_reuse_checks(tmp_path, cfg_smoke):
    arm = arm_spec("C_rr_causal")
    with pytest.raises(FileNotFoundError):
        reuse_r1_model(tmp_path, "E2", arm, "ds12", 0, cfg_smoke, torch.device("cpu"))
    (tmp_path / "checkpoints").mkdir()
    rid = r1_run_id("E2", "C_rr_causal", "ds12", 0)
    torch.save({"model_state": build_model(arm_spec("A_wave"), cfg_smoke).state_dict()},
               tmp_path / "checkpoints" / f"{rid}.best.pt")
    with pytest.raises(FingerprintMismatch):              # wrong architecture for this arm
        reuse_r1_model(tmp_path, "E2", arm, "ds12", 0, cfg_smoke, torch.device("cpu"))
    torch.save({"model_state": build_model(arm, cfg_smoke).state_dict()}, tmp_path / "checkpoints" / f"{rid}.best.pt")
    (tmp_path / "hyperparameters.json").write_text(json.dumps({"dropout": 0.99}))
    with pytest.raises(FingerprintMismatch):              # different hyper-parameters
        reuse_r1_model(tmp_path, "E2", arm, "ds12", 0, cfg_smoke, torch.device("cpu"))
    (tmp_path / "hyperparameters.json").write_text(json.dumps({"dropout": float(cfg_smoke.model.dropout)}))
    m, r = reuse_r1_model(tmp_path, "E2", arm, "ds12", 0, cfg_smoke, torch.device("cpu"))
    assert r == rid
