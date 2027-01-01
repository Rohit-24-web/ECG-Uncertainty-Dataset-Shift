"""R1 compatibility, missing data handling, imports, and the end-to-end mini pipeline."""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_all_modules_import():
    for m in ("ecg_r2.config", "ecg_r2.constants", "ecg_r2.io", "ecg_r2.patients", "ecg_r2.splits",
              "ecg_r2.matching", "ecg_r2.beats", "ecg_r2.features", "ecg_r2.data", "ecg_r2.metrics",
              "ecg_r2.bootstrap", "ecg_r2.detectors", "ecg_r2.integrity", "ecg_r2.training",
              "ecg_r2.status", "ecg_r2.reporting", "ecg_r2.archive", "ecg_r2.synthetic",
              "experiments.common", "experiments.e0_preflight", "experiments.p_protocol",
              "experiments.e1_strict_mitbih", "experiments.e2_incart", "experiments.e3_nested_cv",
              "experiments.e4_patient_shift", "experiments.e5_statistics", "experiments.e6_shift",
              "experiments.e7_rr_context", "experiments.e8_rpeak", "experiments.e9_integrity", "run_r2"):
        importlib.import_module(m)


def test_snapshot_verified_and_imports_come_from_it():
    from ecg_r2.r1_resolver import SNAPSHOT, verify_snapshot
    assert verify_snapshot()["ok"]
    import src.training.trainer as t
    import revision_r1.features as f
    assert str(SNAPSHOT) in t.__file__ and str(SNAPSHOT) in f.__file__
    import ecg_r2, experiments, run_r2
    for m in (ecg_r2, experiments, run_r2):          # the packaged copy, not another checkout
        assert str(ROOT) in str(Path(m.__file__).resolve()), m.__file__


def test_arms_and_run_ids_identical_to_r1(tmp_path, monkeypatch):
    monkeypatch.setenv("ECG_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("ECG_OUTPUT_ROOT", str(tmp_path))
    run_r1 = importlib.import_module("revision_r1.run_r1")
    from revision_r1.train import run_id
    from ecg_r2.constants import ARMS, VAL5
    from ecg_r2.training import arm_spec, r1_run_id
    assert set(ARMS) == set(run_r1.ARMS) and VAL5 == run_r1.VAL5
    for a in ARMS:
        r1 = run_r1.arm_spec(a)
        r2 = arm_spec(a)
        assert (r1["feature_set"], r1["n_ch"], r1["n_rr"], r1["pipe"]) == (r2["feature_set"], r2["n_ch"], r2["n_rr"], r2["pipe"])
        assert run_id("E2", a, "ds12", 3) == r1_run_id("E2", a, "ds12", 3)
    names = [l.split("\t")[0] for l in (ROOT / "tests" / "fixtures" / "prediction_files_index.txt").read_text().splitlines()
             if l.split("\t")[0].endswith(".npz")]
    assert len(names) == 750 and f"{r1_run_id('E1', 'A_wave', 'cv0', 0)}_cvtest.npz" in names


def test_table11_counts_from_real_r1_tables():
    from experiments.e7_rr_context import count, r1_table_counts
    rows = r1_table_counts(ROOT / "tests" / "fixtures" / "r1_tables")
    c = {r["question"]: r for r in count(rows)}
    assert c["causal context vs causal RR"]["n_significant_improvements"] == 2
    assert set(c["causal context vs causal RR"]["sets_improved"].split("; ")) == {"SVDB", "swap (DS-1)"}
    assert c["full context vs non-causal RR"]["n_significant_improvements"] == 3
    inc = [r for r in rows if r["eval_set"] == "INCART" and r["a"] == "D_ctx_full_rr8" and r["b"] == "B_rr8"][0]
    assert abs(inc["p_holm"] - 0.044) < 1e-9


def test_missing_dataset_fails_only_that_experiment(ctx_factory):
    from experiments import e2_incart, p_protocol
    ctx = ctx_factory()
    ctx.data.dirs.pop("incart")
    ctx.data.problems["incart"] = "removed for the test"
    ctx.status.run("R2-P", p_protocol.run, ctx)
    assert ctx.status.get("R2-P")["status"] == "TESTED_SYNTHETIC"
    ctx.status.run("R2-E2", e2_incart.run, ctx)
    st = ctx.status.get("R2-E2")
    assert st["status"] == "FAILED" and "incart" in st["detail"].lower()


def test_protocol_freeze_refuses_changes(ctx_factory):
    from experiments import p_protocol
    ctx = ctx_factory()
    ctx.settings.smoke = False
    p_protocol.freeze(ctx)
    ctx.settings.n_boot = ctx.settings.n_boot + 1
    with pytest.raises(p_protocol.ProtocolChanged):
        p_protocol.freeze(ctx)


@pytest.mark.slow
def test_end_to_end_smoke_pipeline(tmp_path):
    """The real runner, every experiment, on synthetic WFDB data and synthetic R1 artefacts."""
    import run_r2
    out = tmp_path / "smoke"
    rc = run_r2.main(["--mode", "smoke_test", "--out", str(out), "--device", "cpu"])
    assert rc == 0
    st = json.loads((out / "r2_status.json").read_text())
    for k in ("R2-E0 preflight", "R2-P protocol/splits", "R2-E1 strict MIT-BIH", "R2-E2 INCART aggregation",
              "R2-E3 nested CV", "R2-E4 familiar vs unseen", "R2-E5 statistics", "R2-E6 shift ladder",
              "R2-E7 RR/context", "R2-E8 R-peak"):
        assert st[k]["status"] == "TESTED_SYNTHETIC", (k, st[k])
    T = out / "tables"
    from experiments.e9_integrity import EXTENDED_TABLES, REQUIRED_TABLES
    import pandas as pd
    for name in REQUIRED_TABLES + EXTENDED_TABLES:
        assert (T / name).exists(), name
        if name.endswith((".csv", ".gz")):
            assert len(pd.read_csv(T / name)) > 0, name
    integ = json.loads((T / "r2_integrity_checks.json").read_text())
    assert integ["summary"]["n_failed"] == 0, integ["summary"]
    summ = pd.read_csv(T / "r2_incart_aggregation_paired.csv")
    assert (summ["n_clusters"].dropna() > 0).all()
    lad = pd.read_csv(T / "r2_shift_ladder_summary.csv")
    assert set(lad["category"]) >= {"preprocessing_sensitivity", "heldout_cohort_heterogeneity",
                                    "cross_database", "familiar_vs_unseen_patient"}
    prep = lad[lad["category"] == "preprocessing_sensitivity"]
    assert (prep["resampling"] == "joint").all()
    assert (lad[lad["category"] == "cross_database"]["resampling"] == "independent").all()
    assert (out / "ECG_R2_RESULTS_BUNDLE.zip").exists() and (out / "ECG_R2_PREDICTIONS.zip").exists()
    for f in ("fig_r2_e1_strict_vs_original", "fig_r2_e6_shift_ladder"):
        assert (out / "figures" / f"{f}.pdf").exists() and (out / "figures" / f"{f}.png").exists()
    assert "Comment 6" in (T / "r2_reviewer_coverage.md").read_text()
    # resume: nothing is retrained
    n_before = sum(json.loads(p.read_text()).get("n_training_sessions", 0) for p in (out / "runs").glob("*/meta.json"))
    rc = run_r2.main(["--mode", "resume", "--out", str(out), "--device", "cpu", "--config",
                      str(ROOT / "configs" / "r2_config.yaml")])
    n_after = sum(json.loads(p.read_text()).get("n_training_sessions", 0) for p in (out / "runs").glob("*/meta.json"))
    assert rc == 0 and n_after == n_before
