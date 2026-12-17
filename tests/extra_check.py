"""Checks for sections 29-31 and the server-run path, on synthetic data.

    python tests/extra_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.coverage import assess, write_coverage
from experiments.revision_extra import familiarity_analysis, nn_distance, train_val_test_table
from experiments.run_sweeps import run_multiseed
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
    cfg.training.epochs, cfg.training.patience, cfg.training.num_workers = 2, 99, 0
    cfg.training.batch_size = 64
    cfg.uncertainty.mc_samples = 4
    dev = get_device()
    set_seed(0)
    io = ResultsIO(tempfile.mkdtemp())
    data = make_synth_data(cfg, 900, 200, 300)
    X_ext, _ = synth_dataset(250, 187, seed=7, shift=0.6)

    print("[nn] nearest-neighbour distance is exact")
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(50, 7)), rng.normal(size=(80, 7))
    brute = np.sqrt(((A[:, None, :] - B[None]) ** 2).sum(-1)).min(1)
    ok("nn_exact", np.allclose(nn_distance(A, B, dev, chunk=16), brute, atol=1e-3))
    loo = nn_distance(B[:10], B, dev, exclude_self=True)
    d = np.sqrt(((B[:10, None, :] - B[None]) ** 2).sum(-1))
    np.fill_diagonal(d[:, :10], np.inf)
    ok("nn_leave_one_out", np.allclose(loo, d.min(1), atol=1e-3))

    rows = run_multiseed(data, cfg, io, dev, X_ood=X_ext, models=["ECGNet", "PlainCNN1D"],
                         seeds=[0, 1], include_svm=False, resume=False)

    print("[29] train / val / test")
    tvt = train_val_test_table(rows, data, cfg, io, dev, verbose=False)
    ok("tvt_runs", len(tvt["runs"]) == 4)
    ok("tvt_summary_file", io.path("tables", "revision_train_val_test_summary.csv").exists())
    ok("tvt_range", tvt["runs"][["train_macro_f1", "test_macro_f1"]].stack().between(0, 1).all())

    print("[30] familiarity")
    fam = familiarity_analysis(rows, data, X_ext, cfg, io, dev, n_train_probe=200, verbose=False)
    ok("fam_spaces", set(fam["space"]) == {"raw input", "penultimate features"})
    ok("fam_models", set(fam.loc[fam["space"] != "raw input", "model"]) == {"ECGNet", "PlainCNN1D"})
    raw = fam[(fam["space"] == "raw input")].set_index("set")
    ok("fam_shift_detected", raw.loc["PTB-XL (external)", "auroc_vs_test"] > 0.6,
       f"shifted synthetic set auroc_vs_test={raw.loc['PTB-XL (external)', 'auroc_vs_test']:.3f}")
    fam0 = familiarity_analysis(rows, data, None, cfg, io, dev, n_train_probe=100, verbose=False)
    ok("fam_without_external", "PTB-XL (external)" not in set(fam0["set"]))

    print("[31] coverage report")
    items, _ = assess(io.results)
    st = {i["id"]: i["status"] for i in items}
    ok("cov_tvt_done", st["R4.3"] == "DONE")
    # R3.4 needs both the familiarity table (section 30) and the inter-patient gap
    # (section 36); with only the first it must be PARTIAL, never DONE.
    ok("cov_fam_partial_without_ds12", st["R3.4"] == "PARTIAL")
    ok("cov_missing_honest", st["R1.4"] == "MISSING" and st["R3.3"] == "MISSING")
    ok("cov_writing", st["R1.3"].startswith("WRITING"))
    (io.path("logs", "revision_annotated_datasets.json")).write_text(json.dumps(
        {"incart": {"beats": 500, "status": "PARTIAL", "n_records_completed": 3}}))
    items, _ = assess(io.results)
    ok("cov_partial_not_done", {i["id"]: i["status"] for i in items}["R3.3"] == "PARTIAL")
    text = write_coverage(io, Path(io.root))
    ok("cov_file", (Path(io.root) / "REVIEWER_COVERAGE.md").exists() and "R3.4" in text)

    print(f"\nALL {len(OK)} CHECKS PASSED")


if __name__ == "__main__":
    main()
