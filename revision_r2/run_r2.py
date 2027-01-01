#!/usr/bin/env python
"""Revision R2 runner.

    python run_r2.py --mode audit        preflight, protocol freeze, mapping, leakage audit
    python run_r2.py --mode smoke_test   whole pipeline on synthetic WFDB data (CPU is fine)
    python run_r2.py --mode required     all mandatory reviewer corrections
    python run_r2.py --mode extended     nested CV, familiar-vs-unseen, extra arms
    python run_r2.py --mode full         required, then extended
    python run_r2.py --mode resume       repeat the last mode; finished work is skipped
    python run_r2.py --mode verify       integrity audit + archive checks
    python run_r2.py --mode package      reports, figures and the two result archives
Options: --only E2[,E7,...]  --stats-only  --out DIR  --config FILE  --hours H
         --device cpu|cuda  --allow-default-hparams
Stop safely: touch <outputs>/STOP_REQUESTED (or Ctrl-C once); the current epoch is
checkpointed and the next run resumes there.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from ecg_r2 import VERSION  # noqa: E402
from ecg_r2.config import load_settings, r1_model_config  # noqa: E402
from ecg_r2.io import atomic_write_json, disk_free_gb  # noqa: E402
from ecg_r2.r1_resolver import ensure_snapshot_on_path, verify_snapshot  # noqa: E402

ensure_snapshot_on_path()

REQUIRED = ["E0", "P", "E1", "E2", "E8", "E6", "E7", "E5", "R", "E9", "R"]
EXTENDED = ["E0", "P", "E1", "E3", "E4", "E6m", "E7", "E5", "R", "E9", "R"]
AUDIT = ["E0", "P", "T11", "R"]
STATS = ["P", "E7", "E5", "R", "E9", "R"]


def build_ctx(args, smoke: bool):
    from experiments.common import Ctx, install_signal_handlers
    from ecg_r2.data import R2Data
    from ecg_r2.status import StatusBook
    overrides = {}
    if args.out:
        overrides["r2_outputs"] = args.out
    s = load_settings(args.config, smoke=smoke, overrides=overrides)
    if smoke:
        base = Path(args.out) if args.out else s.paths.r2_outputs / "smoke_test"
        s.paths.r2_outputs = base
        s.paths.data_root = base / "synthetic_data"
        s.paths.r1_outputs = base / "synthetic_r1_outputs"
        s.paths.old_outputs = base / "no_old_outputs"
        s.paths.previous_results = base / "no_previous_results"
        s.paths.r1_source = base / "no_r1_source"
        s.extra["e4_guard_s"] = 3.0
    if args.hours is not None:
        s.hours = float(args.hours)
    out = Path(s.paths.r2_outputs)
    out.mkdir(parents=True, exist_ok=True)
    if smoke and not (s.paths.data_root / "physionet" / "mitdb" / "100.hea").exists():
        from ecg_r2.synthetic import make_databases
        print(f"[smoke] writing synthetic WFDB databases to {s.paths.data_root}", flush=True)
        make_databases(s.paths.data_root, seconds=float(s.raw["smoke"]["records_seconds"]))
    from ecg_r2.config import HyperparameterError
    hp_problem = None
    try:
        cfg = r1_model_config(s, allow_default_hparams=args.allow_default_hparams)
    except HyperparameterError as exc:
        if args.mode not in ("audit", "verify", "package"):
            raise SystemExit(f"ERROR: {exc}")
        hp_problem = str(exc)                    # no training in these modes: report it
        cfg = r1_model_config(s, allow_default_hparams=True)
    import torch
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = R2Data(s, cfg)
    try:
        data.locate(require_mitdb=True)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"ERROR: {exc}. Set ECG_DATA_ROOT to the folder that contains the raw "
                         "PhysioNet databases (see TROUBLESHOOTING.md).")
    if smoke and not (s.paths.r1_outputs / "predictions").exists():
        from ecg_r2.synthetic import make_fake_r1
        make_fake_r1(s.paths.r1_outputs, ROOT / "tests" / "fixtures", data, cfg,
                     s.seeds_main, s.seeds_aux, s.seeds_cv)
    if smoke:
        # read the (synthetic) R1 hyper-parameter record exactly as on the workstation
        cfg = r1_model_config(s, allow_default_hparams=args.allow_default_hparams)
        data.cfg = cfg
    status = StatusBook(out / "r2_status.json", smoke=smoke)
    ctx = Ctx(settings=s, cfg=cfg, data=data, device=dev, out=out, status=status)
    if hp_problem:
        ctx.data.problems["r1_hyperparameters"] = hp_problem
    if s.hours and s.hours > 0:
        ctx.deadline = time.time() + s.hours * 3600
    install_signal_handlers(ctx)
    return ctx


def statistical_methods_text(ctx) -> str:
    base = (ROOT / "STATISTICAL_METHODS.md").read_text() if (ROOT / "STATISTICAL_METHODS.md").exists() else ""
    s = ctx.settings
    return base + (f"\n\n## Parameters of this run\n\n- bootstrap replicates: {s.n_boot}\n"
                   f"- confidence level: {s.ci_level}\n- bootstrap seed: {s.bootstrap_seed}\n"
                   f"- seeds: main {s.seeds_main}, CV {s.seeds_cv}, auxiliary {s.seeds_aux}\n"
                   f"- smoke test (synthetic data): {s.smoke}\n")


def tests_state() -> dict:
    f = ROOT / "TEST_REPORT.md"
    return {"passed": f.exists() and "Result: PASSED" in f.read_text()}


def step(ctx, name: str):
    from experiments import (e0_preflight, e1_strict_mitbih, e2_incart, e3_nested_cv,
                             e4_patient_shift, e5_statistics, e6_shift, e7_rr_context, e8_rpeak,
                             e9_integrity, p_protocol)
    from ecg_r2 import reporting
    from ecg_r2.io import write_table
    if ctx.stop_requested():
        ctx.log(f"stop requested: {name} not started")
        return
    free = disk_free_gb(ctx.out)
    if free < ctx.settings.extra.get("min_free_disk_gb", 5) and name in ("E1", "E2", "E3", "E4", "E8"):
        ctx.status.set(f"R2-{name}", "FAILED", detail=f"only {free:.1f} GB free disk")
        return
    ctx.log(f"=== {name} ===")
    if name == "P":
        if "strict_ds12" in ctx.memo:
            return
        ctx.status.run("R2-P protocol/splits", p_protocol.run, ctx)
        if "strict_ds12" not in ctx.memo:
            raise SystemExit("protocol/split step failed; nothing else can run (see r2_status.json)")
    elif name == "E0":
        ctx.status.run("R2-E0 preflight", e0_preflight.run, ctx)
    elif name == "T11":
        rows = e7_rr_context.r1_table_counts(ctx.r1_root() / "tables")
        write_table(ctx.tables("r2_table11_audit.csv"), rows)
        write_table(ctx.tables("r2_table11_audit_counts.csv"), e7_rr_context.count(rows))
    elif name == "E1":
        ctx.status.run("R2-E1 strict MIT-BIH", e1_strict_mitbih.run, ctx)
    elif name == "E2":
        ctx.status.run("R2-E2 INCART aggregation", e2_incart.run, ctx)
    elif name == "E3":
        ctx.status.run("R2-E3 nested CV", e3_nested_cv.run, ctx)
    elif name == "E4":
        ctx.status.run("R2-E4 familiar vs unseen", e4_patient_shift.run, ctx)
    elif name == "E5":
        ctx.status.run("R2-E5 statistics", e5_statistics.run, ctx)
    elif name == "E6":
        ctx.status.run("R2-E6 shift ladder", e6_shift.run, ctx)
    elif name == "E6m":
        e6_shift.merge_e4(ctx)
    elif name == "E7":
        ctx.status.run("R2-E7 RR/context", e7_rr_context.run, ctx)
    elif name == "E8":
        ctx.status.run("R2-E8 R-peak", e8_rpeak.run, ctx)
    elif name == "E9":
        ctx.status.run("R2-E9 integrity", e9_integrity.run, ctx)
        _promote_validated(ctx)
    elif name == "R":
        reporting.write_all(ctx.out, ctx.status.data, statistical_methods_text(ctx),
                            ctx.memo.get("runtime_estimate"), tests_state())


def _promote_validated(ctx):
    """COMPLETED_REAL_DATA -> VALIDATED for experiments when the integrity audit passed."""
    f = ctx.tables("r2_integrity_checks.json")
    if ctx.settings.smoke or not f.exists():
        return
    if json.loads(f.read_text())["summary"]["n_failed"] == 0:
        for k, v in list(ctx.status.data.items()):
            if v.get("status") == "COMPLETED_REAL_DATA":
                ctx.status.set(k, "VALIDATED")


def package(ctx) -> dict:
    from ecg_r2.archive import build_bundles
    res = build_bundles(ctx.out, ROOT)
    atomic_write_json(ctx.tables("r2_archives.json"), res)
    print(json.dumps(res, indent=1))
    return res


def verify(ctx) -> dict:
    from ecg_r2.archive import verify_zip
    step(ctx, "P")
    step(ctx, "E9")
    out = {"integrity": json.loads(ctx.tables("r2_integrity_checks.json").read_text())["summary"],
           "snapshot": verify_snapshot()["ok"]}
    for z in ("ECG_R2_RESULTS_BUNDLE.zip", "ECG_R2_PREDICTIONS.zip"):
        p = ctx.out / z
        out[z] = verify_zip(p) if p.exists() else "not built (run --mode package)"
    print(json.dumps(out, indent=1, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["audit", "smoke_test", "required", "extended",
                                                      "full", "resume", "verify", "package"])
    ap.add_argument("--only", default=None, help="comma list of steps, e.g. E2 or E5,E7")
    ap.add_argument("--stats-only", action="store_true", help="recompute statistics and reports only")
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])
    ap.add_argument("--allow-default-hparams", action="store_true")
    args = ap.parse_args(argv)
    mode = args.mode
    print(f"Revision R2 {VERSION} - mode {mode}", flush=True)
    smoke = mode == "smoke_test"
    state_file = None
    if mode == "resume":
        s = load_settings(args.config, overrides={"r2_outputs": args.out} if args.out else None)
        sf = Path(s.paths.r2_outputs) / "r2_state.json"
        if not sf.exists():
            print("nothing to resume (no r2_state.json)")
            return 1
        mode = json.loads(sf.read_text())["last_mode"]
        smoke = mode == "smoke_test"
        print(f"resuming mode {mode}", flush=True)
    ctx = build_ctx(args, smoke)
    state_file = ctx.out / "r2_state.json"
    if mode not in ("verify", "package"):
        atomic_write_json(state_file, {"last_mode": mode, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                                       "version": VERSION, "only": args.only})
    if mode == "verify":
        verify(ctx)
        return 0
    if mode == "package":
        step(ctx, "P")
        step(ctx, "R")
        step(ctx, "E9")
        step(ctx, "R")
        package(ctx)
        return 0
    if args.stats_only:
        steps = STATS
    elif args.only:
        steps = ["P"] + [x.strip() for x in args.only.split(",") if x.strip()]
    elif mode == "audit":
        steps = AUDIT
    elif mode == "required":
        steps = REQUIRED
    elif mode == "extended":
        steps = EXTENDED
    else:                                    # full and smoke_test: required first, then extended
        steps = REQUIRED + ["EXT"] + EXTENDED
    for st in steps:
        if st == "EXT":
            ctx.extended = True
            continue
        if mode == "extended":
            ctx.extended = True
        step(ctx, st)
        if ctx.stop_requested():
            ctx.log("stopped on request; resume with: python run_r2.py --mode resume")
            break
    if smoke and not ctx.stop_requested():
        package(ctx)
        verify(ctx)
    atomic_write_json(state_file, {**json.loads(state_file.read_text()),
                                   "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   "stopped_early": ctx.stop_requested()})
    bad = {k: v["status"] for k, v in ctx.status.data.items() if v.get("status") in ("FAILED", "PARTIAL")}
    print("\nfinished." + (f" Attention: {bad}" if bad else " No failed or partial experiment."), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
