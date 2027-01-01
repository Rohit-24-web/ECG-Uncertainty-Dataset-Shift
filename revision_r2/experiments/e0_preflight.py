"""Phase 0: environment, data, R1 artefacts, compatibility, plan and runtime estimate.

Writes r2_environment.json, r2_preflight_audit.json (+ .md), r2_artifact_inventory.csv,
r2_runtime_report.json (estimate part). Never modifies an R1 file.
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from ecg_r2 import VERSION
from ecg_r2.constants import ARMS, PRIORITY_ARMS
from ecg_r2.io import atomic_write_json, atomic_write_text, disk_free_gb, sha256_file, write_table
from ecg_r2.r1_resolver import compare_with_workstation, verify_snapshot

from .common import Ctx

PKGS = ["numpy", "scipy", "pandas", "sklearn", "torch", "wfdb", "yaml", "matplotlib"]
R1_NPZ_KEYS = {"y_true", "y_pred", "probs", "mc_entropy", "mc_mi", "record"}
R1_NAME = re.compile(r"^r1_(E\d)_(.+)_(cv\d|ds12|swap|ds12det|agg|ds1only)_s(\d+)_([0-9a-f]{8})")


def environment() -> Dict:
    env = {"r2_version": VERSION, "python": sys.version.split()[0], "executable": sys.executable,
           "platform": platform.platform(), "cpu_count": os.cpu_count(), "packages": {}}
    for p in PKGS:
        try:
            m = importlib.import_module(p)
            env["packages"][p] = getattr(m, "__version__", "present")
        except Exception as exc:  # noqa: BLE001
            env["packages"][p] = f"MISSING ({type(exc).__name__})"
    try:
        with open("/proc/meminfo") as fh:
            mem = {l.split(":")[0]: int(l.split()[1]) for l in fh if l.split()}
        env["ram_total_gb"] = round(mem.get("MemTotal", 0) / 1e6, 2)
        env["ram_available_gb"] = round(mem.get("MemAvailable", 0) / 1e6, 2)
    except OSError:
        env["ram_total_gb"] = None
    try:
        import torch
        env["torch_cuda_build"] = torch.version.cuda
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            env["gpu"] = prop.name
            env["gpu_memory_gb"] = round(prop.total_memory / 1e9, 2)
            free, total = torch.cuda.mem_get_info()
            env["gpu_free_gb"] = round(free / 1e9, 2)
            env["amp"] = "enabled (CUDA autocast in R1 Trainer)"
        else:
            env["amp"] = "disabled (CPU)"
    except Exception as exc:  # noqa: BLE001
        env["cuda_available"] = False
        env["torch_error"] = repr(exc)
    return env


def _check_r1_npz(f: Path) -> Dict:
    d = {"readable": False}
    try:
        z = np.load(f, allow_pickle=False)
        keys = set(z.files)
        d["keys_ok"] = R1_NPZ_KEYS <= keys
        d["has_beat_ids"] = "beat_id" in keys
        if d["keys_ok"]:
            n = len(z["y_true"])
            p = z["probs"]
            d["n_beats"] = int(n)
            d["shapes_ok"] = (len(z["y_pred"]) == n and p.shape == (n, 4) and len(z["record"]) == n)
            d["finite_ok"] = bool(np.isfinite(p).all() and np.isfinite(z["mc_entropy"]).all())
            d["prob_sum_ok"] = bool(np.allclose(p.sum(1), 1.0, atol=1e-3)) if n else True
            d["labels_ok"] = bool(np.isin(z["y_true"], [0, 1, 2, 3]).all())
        d["readable"] = True
    except Exception as exc:  # noqa: BLE001
        d["error"] = repr(exc)
    return d


def _check_r1_ckpt(f: Path, cfg) -> Dict:
    d = {"readable": False}
    try:
        import torch
        from ecg_r2.training import arm_spec, build_model
        st = torch.load(f, map_location="cpu", weights_only=False)
        d["readable"] = "model_state" in st
        m = R1_NAME.match(f.name)
        if m and m.group(2) in ARMS:
            arm = arm_spec(m.group(2))
            model = build_model(arm, cfg)
            model.load_state_dict(st["model_state"])
            d["architecture_compatible"] = True
        else:
            d["architecture_compatible"] = None
    except Exception as exc:  # noqa: BLE001
        d["error"] = repr(exc)[:300]
        d["architecture_compatible"] = False
    return d


def inventory(ctx: Ctx, check_all: bool = True) -> List[Dict]:
    root = ctx.r1_root()
    rows = []
    for kind, pattern in (("checkpoint", "checkpoints/*.best.pt"), ("prediction", "predictions/*.npz")):
        for f in sorted(root.glob(pattern)):
            m = R1_NAME.match(f.name)
            row = {"type": kind, "path": str(f), "size_bytes": f.stat().st_size,
                   "experiment": m.group(1) if m else None, "arm": m.group(2) if m else None,
                   "split": m.group(3) if m else None, "seed": int(m.group(4)) if m else None}
            if check_all:
                row.update(_check_r1_npz(f) if kind == "prediction" else _check_r1_ckpt(f, ctx.cfg))
            rows.append(row)
    for f in ("hyperparameters.json", "aggregation_split.json", "swap_split.json",
              "data_integrity.json", "selection.json", "PROTOCOL.json", "status.json"):
        p = root / f
        rows.append({"type": "r1_record", "path": str(p), "exists": p.exists(),
                     "size_bytes": p.stat().st_size if p.exists() else None,
                     "sha256": sha256_file(p) if p.exists() else None})
    return rows


def reuse_plan() -> List[Dict]:
    """What each R2 experiment needs (fixed by design, independent of results)."""
    return [
        {"experiment": "R2-E1 strict MIT-BIH", "needs": "retraining",
         "why": "201 is in R1's DS-1 validation set, 202 in R1's DS-2 test set and swap training "
                "set; every DS-1 CV fold contains 201", "reuse": "R1 predictions for the "
                "original protocol and the test-only exclusion diagnostic (inference not needed)"},
        {"experiment": "R2-E2 INCART aggregation", "needs": "retraining",
         "why": "R1 aggregation split shares 16 of 22 test patients with training/validation",
         "reuse": "none (R1 E5 is superseded and reported only descriptively)"},
        {"experiment": "R2-E3 nested CV", "needs": "retraining (extended mode)", "why": "new design",
         "reuse": "none"},
        {"experiment": "R2-E4 familiar vs unseen", "needs": "retraining (extended mode)",
         "why": "R1 models saw complete recordings", "reuse": "none"},
        {"experiment": "R2-E5 statistics", "needs": "statistical recomputation",
         "why": "patient clusters, no endpoint averaging", "reuse": "all R1 prediction files"},
        {"experiment": "R2-E6 shift ladder", "needs": "inference + statistics",
         "why": "scores not stored by R1; corrected intervals need per-seed scores",
         "reuse": "R1 E2 checkpoints (A_wave, C_rr_causal, seeds 0-4) read only; strict models from E1"},
        {"experiment": "R2-E7 RR/context", "needs": "statistical recomputation",
         "why": "corrected paired tests", "reuse": "R1 predictions + E1 strict predictions"},
        {"experiment": "R2-E8 R-peak", "needs": "inference + retraining of detector-trained arms",
         "why": "R1 matching not one-to-one; R1 files have no beat ids",
         "reuse": "strict annotation-trained models from E1"},
        {"experiment": "R2-E9 integrity", "needs": "checks only", "why": "", "reuse": "all outputs"},
    ]


def runtime_estimate(ctx: Ctx) -> Dict:
    """From R1's training logs (median seconds per run); a pilot fills gaps later."""
    times = []
    for f in (ctx.r1_root() / "logs").glob("r1_*_train.json"):
        try:
            t = json.loads(f.read_text()).get("train_time_s")
            if t:
                times.append(float(t))
        except Exception:  # noqa: BLE001
            pass
    s = ctx.settings
    n_req = (5 * s.seeds_main + 5 * s.seeds_aux + 5 * 5 * s.seeds_cv     # E1
             + 2 * s.seeds_aux                                          # E2 aggregation
             + 3 * s.seeds_aux)                                         # E8 detector-trained
    n_ext = (3 * s.seeds_main                                          # extra arms ds12
             + 5 * (5 * 3 * 8 + 5 * s.seeds_cv)                        # E3 nested
             + 2 * 2 * s.seeds_aux)                                     # E4
    med = float(np.median(times)) if times else None
    est = {"source": f"{len(times)} R1 training logs" if times else "no R1 logs: pilot needed",
           "median_train_seconds_per_run": med,
           "n_training_runs_required": n_req, "n_training_runs_extended": n_ext}
    if med:
        # inference + MC dropout + data extraction overhead measured in R1 at ~1.6x training
        est["required_training_hours"] = round(n_req * med * 1.6 / 3600, 2)
        est["extended_training_hours"] = round(n_ext * med * 1.6 / 3600, 2)
    est["statistics_note"] = ("bootstrap is vectorised and exact; ~1-3 min per evaluation "
                              "family at 5000 replicates on CPU")
    est["first_run_extraction_note"] = ("beat extraction for ~25 pipeline/database combinations "
                                        "is cached after the first pass (~20-40 min once)")
    return est


def pilot(ctx: Ctx, n_steps: int = 20) -> Dict:
    """Measured training speed on this device for the largest arm (causal context), used
    when R1's logs are absent and recorded always. No model is saved."""
    import torch
    from ecg_r2.training import arm_spec, build_model
    arm = arm_spec("E_ctx_causal")
    model = build_model(arm, ctx.cfg).to(ctx.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bs = int(ctx.cfg.training.batch_size)
    n_in = arm["n_ch"] * int(ctx.cfg.representation.input_length) + arm["n_rr"]
    x = torch.randn(bs, n_in, device=ctx.device)
    y = torch.randint(0, 4, (bs,), device=ctx.device)
    use_amp = ctx.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for i in range(n_steps + 3):
        if i == 3:
            if ctx.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if ctx.device.type == "cuda":
        torch.cuda.synchronize()
    sec_step = (time.time() - t0) / n_steps
    beats = 37000                                   # strict DS-1 training beats (approx.)
    epoch_s = sec_step * beats / bs
    return {"device": str(ctx.device), "batch_size": bs, "seconds_per_step": round(sec_step, 5),
            "estimated_seconds_per_epoch_37k_beats": round(epoch_s, 2),
            "estimated_seconds_per_run_15_epochs_plus_eval": round(epoch_s * 15 * 1.6, 1)}


def run(ctx: Ctx) -> Dict:
    env = environment()
    env["disk_free_gb_outputs"] = round(disk_free_gb(ctx.out), 1)
    atomic_write_json(ctx.tables("r2_environment.json"), env)
    audit = {"r2_version": VERSION, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
             "paths": ctx.settings.paths.as_dict(), "output_root": str(ctx.out),
             "smoke_test": ctx.settings.smoke}
    audit["snapshot"] = verify_snapshot()
    audit["workstation_r1_source"] = compare_with_workstation(ctx.settings.paths.r1_source)
    audit["datasets"] = ctx.data.summary()
    audit["hyperparameter_source"] = ctx.cfg.get("r2_hparam_source")
    inv = inventory(ctx, check_all=True)
    write_table(ctx.tables("r2_artifact_inventory.csv"), inv)
    ck = [r for r in inv if r["type"] == "checkpoint"]
    pr = [r for r in inv if r["type"] == "prediction"]
    by_exp = {}
    for r in ck:
        by_exp.setdefault(r.get("experiment"), [0, 0])[0] += 1
    for r in pr:
        by_exp.setdefault(r.get("experiment"), [0, 0])[1] += 1
    audit["r1_artifacts"] = {
        "n_checkpoints": len(ck), "n_predictions": len(pr),
        "expected": {"checkpoints": 270, "predictions": 750,
                     "checkpoints_by_experiment": {"E1": 120, "E2": 80, "E3": 35, "E4": 15, "E5": 20}},
        "by_experiment_checkpoints_predictions": by_exp,
        "unreadable_checkpoints": [r["path"] for r in ck if not r.get("readable")],
        "incompatible_checkpoints": [r["path"] for r in ck if r.get("architecture_compatible") is False],
        "bad_predictions": [r["path"] for r in pr if not (r.get("readable") and r.get("keys_ok")
                                                         and r.get("shapes_ok") and r.get("finite_ok")
                                                         and r.get("prob_sum_ok"))],
        "predictions_with_beat_ids": sum(bool(r.get("has_beat_ids")) for r in pr)}
    idx = ctx.r1_root() / "prediction_files_index.txt"
    if idx.exists():
        listed = [l.split("\t")[0] for l in idx.read_text().splitlines()
                  if l.strip() and l.split("\t")[0].endswith(".npz")]
        have = {Path(r["path"]).name for r in pr}
        audit["r1_artifacts"]["listed_in_index_but_missing"] = sorted(set(listed) - have)[:50]
    audit["reuse_plan"] = reuse_plan()
    audit["runtime_estimate"] = runtime_estimate(ctx)
    try:
        audit["runtime_estimate"]["pilot"] = pilot(ctx)
        if not audit["runtime_estimate"].get("median_train_seconds_per_run"):
            per = audit["runtime_estimate"]["pilot"]["estimated_seconds_per_run_15_epochs_plus_eval"]
            audit["runtime_estimate"]["required_training_hours"] = round(
                audit["runtime_estimate"]["n_training_runs_required"] * per / 3600, 2)
            audit["runtime_estimate"]["extended_training_hours"] = round(
                audit["runtime_estimate"]["n_training_runs_extended"] * per / 3600, 2)
            audit["runtime_estimate"]["source"] += "; pilot measurement used"
    except Exception as exc:  # noqa: BLE001
        audit["runtime_estimate"]["pilot_error"] = repr(exc)
    gaps = []
    if audit["r1_artifacts"]["n_checkpoints"] < 270:
        gaps.append(f"only {len(ck)} R1 checkpoints found (expected 270)")
    if audit["r1_artifacts"]["n_predictions"] < 750:
        gaps.append(f"only {len(pr)} R1 prediction files found (expected 750)")
    gaps += [f"{k}: {v}" for k, v in ctx.data.problems.items()]
    audit["gaps"] = gaps
    atomic_write_json(ctx.tables("r2_preflight_audit.json"), audit)
    md = ["# R2 preflight audit", "", f"Version {VERSION}; {audit['time']}", "",
          "## Environment", ""] + [f"- {k}: {v}" for k, v in env.items() if k != "packages"] + \
         ["", "## Packages", ""] + [f"- {k}: {v}" for k, v in env["packages"].items()] + \
         ["", "## Datasets", "", "```", json.dumps(audit["datasets"], indent=1, default=str), "```",
          "", "## R1 artefacts", "", "```", json.dumps(audit["r1_artifacts"], indent=1, default=str)[:6000], "```",
          "", "## What must be retrained, re-run or only recomputed", ""] + \
         [f"- **{p['experiment']}**: {p['needs']}. {p['why']}. Reuse: {p['reuse']}." for p in audit["reuse_plan"]] + \
         ["", "## Runtime estimate", "", "```", json.dumps(audit["runtime_estimate"], indent=1), "```",
          "", "## Gaps", ""] + ([f"- {g}" for g in gaps] or ["- none"])
    atomic_write_text(ctx.tables("r2_preflight_audit.md"), "\n".join(md) + "\n")
    ctx.memo["runtime_estimate"] = audit["runtime_estimate"]
    out = {"gaps": len(gaps)}
    if gaps and not ctx.settings.smoke:
        out["_status"] = "REQUIRES_MANUAL_REVIEW"
        out["_detail"] = "; ".join(gaps)[:500]
    return out
