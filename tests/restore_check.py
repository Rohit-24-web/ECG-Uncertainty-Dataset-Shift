"""Checks the cross-session restore and skip logic on a simulated Kaggle layout.

Builds two fake "earlier session" outputs under a fake /kaggle/input:
  v6  : complete runs (old code, no split_metrics) + a result json with no checkpoint
  v7  : one run complete with newer code, one run killed mid-training (.pt only),
        and a truncated result json, plus figures/CSVs that must be ignored
then restores into a fresh output root and confirms what run_single skips.

    python tests/restore_check.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_experiment import run_single
from src.restore import find_output_roots, inventory, restore_runs
from src.utils import ResultsIO, get_device, load_config, make_experiment_id, set_seed
from tests.sanity_check import make_synth_data

OK = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    OK.append(name)
    print(f"  PASS  {name} {detail}")


def main():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg.training.epochs, cfg.training.patience, cfg.training.num_workers = 2, 99, 0
    cfg.training.batch_size = 64
    cfg.uncertainty.mc_samples = 2
    dev = get_device()
    set_seed(0)
    data = make_synth_data(cfg, 600, 150, 200)

    tmp = Path(tempfile.mkdtemp())
    # Train three real runs once, in a scratch output.
    scratch = ResultsIO(tmp / "scratch")
    ids = {}
    for seed in (0, 1, 2):
        r = run_single("PlainCNN1D", seed, data, cfg, scratch, dev, resume=False, verbose=False)
        ids[seed] = r["experiment_id"]

    def files(eid):
        return [p for p in scratch.root.rglob(f"{eid}*")]

    # Fake Kaggle inputs, nested like Kaggle mounts notebook outputs.
    v6 = tmp / "kaggle_input" / "arrhythmia-v6" / "ecg_project_out"
    v7 = tmp / "kaggle_input" / "notebooks" / "user" / "arrhythmia-v7" / "ecg_project_out"
    for root in (v6, v7):
        (root / "results" / "logs").mkdir(parents=True)
        (root / "results" / "predictions").mkdir(parents=True)
        (root / "results" / "figures").mkdir(parents=True)
        (root / "results" / "tables").mkdir(parents=True)
        (root / "checkpoints").mkdir(parents=True)

    def put(root, eid, keep=("result", "history", "test", "best", "last"), strip_split=False):
        for p in files(eid):
            rel = p.relative_to(scratch.root)
            kind = ("result" if p.name.endswith("_result.json") else
                    "history" if p.name.endswith("_history.json") else
                    "test" if p.name.endswith("_test.npz") else
                    "best" if p.name.endswith(".best.pt") else
                    "last" if p.name.endswith(".pt") else "other")
            if kind in keep:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, root / rel)
                if kind == "result" and strip_split:
                    d = json.loads((root / rel).read_text()); d.pop("split_metrics", None)
                    (root / rel).write_text(json.dumps(d))

    # v6: seed0 complete (old code), seed1 complete (old code), seed2 result without checkpoint
    put(v6, ids[0], strip_split=True)
    put(v6, ids[1], strip_split=True)
    put(v6, ids[2], keep=("result",), strip_split=True)
    # v7: seed1 complete with newer code; seed2 killed mid-run (.pt only);
    #     a truncated json for a fourth id; figures and CSVs that are not models
    put(v7, ids[1])
    put(v7, ids[2], keep=("last", "best"))      # killed mid-run: both checkpoints, no result
    orphan = make_experiment_id("BiLSTM", 4, "")   # .pt with no best weights: not resumable
    (v7 / "checkpoints" / f"{orphan}.pt").write_bytes((scratch.checkpoints / f"{ids[0]}.pt").read_bytes())
    bogus = make_experiment_id("ResNet1D", 9, "")
    (v7 / "results" / "logs" / f"{bogus}_result.json").write_text('{"experiment_id": "Res')
    (v7 / "results" / "figures" / "fig09_risk_coverage.png").write_bytes(b"png")
    (v7 / "results" / "tables" / "multiseed_raw.csv").write_text("model,seed\nECGNet,0\n")

    print("[1] discovery")
    roots = find_output_roots(tmp / "kaggle_input")
    ok("finds_both_sessions", set(roots) == {v6, v7}, f"{len(roots)} roots")

    print("[2] per-run classification")
    i6, i7 = inventory(v6), inventory(v7)
    ok("v6_complete", i6[ids[0]]["status"] == "COMPLETE" and i6[ids[1]]["status"] == "COMPLETE")
    ok("v6_result_only", i6[ids[2]]["status"] == "RESULT_ONLY",
       "result json without checkpoint is not a finished run")
    ok("v7_partial", i7[ids[2]]["status"] == "PARTIAL")
    ok("truncated_json_ignored", bogus not in i7)
    ok("orphan_last_ignored", orphan not in i7, ".pt without .best.pt is not resumable")

    print("[3] restore into a fresh output root")
    dest = tmp / "working" / "ecg_project_out"
    io = ResultsIO(dest)
    rep = restore_runs(dest, search_root=tmp / "kaggle_input", verbose=True)
    ok("restored_counts", rep["restored_complete"] == 2 and rep["restored_partial_for_resume"] == 1,
       str({k: rep[k] for k in ("restored_complete", "restored_partial_for_resume")}))
    r1 = json.loads((dest / "results" / "logs" / f"{ids[1]}_result.json").read_text())
    ok("prefers_newer_record", "split_metrics" in r1, "seed1 taken from v7 (has split metrics)")
    ok("no_figures_or_csv", not list((dest / "results" / "figures").glob("*")) and
       not list((dest / "results" / "tables").glob("*")))
    ok("partial_has_no_result", not (dest / "results" / "logs" / f"{ids[2]}_result.json").exists()
       and (dest / "checkpoints" / f"{ids[2]}.pt").exists())

    print("[4] skip logic on the restored root")
    ok("complete_skipped", io.has_result(ids[0], require_checkpoint=True) and
       io.has_result(ids[1], require_checkpoint=True))
    ok("partial_not_skipped", not io.has_result(ids[2], require_checkpoint=True))
    # remove a checkpoint: the run must no longer count as complete
    (dest / "checkpoints" / f"{ids[0]}.best.pt").rename(dest / "checkpoints" / "moved.tmp")
    ok("missing_checkpoint_not_skipped", not io.has_result(ids[0], require_checkpoint=True))
    (dest / "checkpoints" / "moved.tmp").rename(dest / "checkpoints" / f"{ids[0]}.best.pt")

    print("[5] run_single skips complete runs and resumes the partial one")
    r = run_single("PlainCNN1D", 0, data, cfg, io, dev, verbose=True)
    ok("run_single_skip", r["experiment_id"] == ids[0])
    r = run_single("PlainCNN1D", 2, data, cfg, io, dev, verbose=True)
    ok("partial_resumed_and_finished", io.has_result(ids[2], require_checkpoint=True))

    print("[6] restore is idempotent")
    rep2 = restore_runs(dest, search_root=tmp / "kaggle_input", verbose=False)
    ok("second_restore_noop", rep2["restored_complete"] == 0 and rep2["restored_partial_for_resume"] == 0,
       f"already complete: {rep2['already_complete_in_destination']}")

    print(f"\nALL {len(OK)} RESTORE CHECKS PASSED")


if __name__ == "__main__":
    main()
