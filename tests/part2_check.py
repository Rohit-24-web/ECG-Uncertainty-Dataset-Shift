"""End-to-end check of the Part II (revision) notebook cells on synthetic data.

Runs the same call sequence the notebook uses, so a signature or shape mistake in
section 25-28 surfaces here in a few minutes instead of after hours of Kaggle
training.

    python tests/part2_check.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.revision_detectors import run_detector_benchmark
from experiments.run_sweeps import run_multiseed
from src.evaluation.compute_cost import benchmark_model, hardware_report
from src.evaluation.metrics import classification_metrics
from src.models.architectures import build_model
from src.models.classical import select_and_fit
from src.models.svm_baseline import extract_features as handcrafted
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
    data = make_synth_data(cfg, 1200, 300, 400)
    X_ext, y_ext = synth_dataset(300, 187, seed=7, shift=0.4)
    rec_ext = np.repeat(np.arange(60), 5)

    print("[25] classical baselines, validation-only selection")
    F_tr, F_va, F_te = handcrafted(data.X_train), handcrafted(data.X_val), handcrafted(data.X_test)
    classical_rows = []
    for nm in ("LogReg", "RandomForest"):
        r = select_and_fit(nm, F_tr, data.y_train, F_va, data.y_val)
        te = classification_metrics(data.y_test, r["model"].predict(F_te),
                                    num_classes=len(cfg.data.class_names))
        classical_rows.append({"model": nm, "test_macro_f1": te["macro_f1"]})
    ok("classical_cell", len(classical_rows) == 2 and
       all(0 <= c["test_macro_f1"] <= 1 for c in classical_rows),
       str([round(c["test_macro_f1"], 3) for c in classical_rows]))

    print("[19] two models x two seeds, as the notebook's multiseed does")
    rows = run_multiseed(data, cfg, io, dev, X_ood=X_ext,
                         models=["ECGNet", "PlainCNN1D"], seeds=[0, 1],
                         include_svm=False, resume=False)
    ok("multiseed_rows", len(rows) == 4 and all(r.get("experiment_id") for r in rows))

    print("[26] detector benchmark, unlabelled external set (the PTB-XL case)")
    df = run_detector_benchmark(rows, data, {"synthetic_ext": (X_ext, None, rec_ext)},
                                cfg, io, dev, n_boot=50, ensemble_size=2)
    want = {"msp", "energy", "softmax_entropy", "mc_entropy", "mc_mutual_info",
            "mahalanobis", "knn", "gda_density", "laplace_entropy"}
    got = set(df["detector"])
    ok("detector_families", want <= got, f"{len(want & got)}/{len(want)} families present")
    ok("detector_ci", df["auroc_ci_low"].notna().any() and
       (df.dropna(subset=["auroc_ci_low"]).eval("auroc_ci_low <= auroc_all <= auroc_ci_high")).all(),
       "bootstrap interval brackets the point estimate")
    ok("detector_proxy_flag",
       (df["external_labels"] == "PREDICTED (proxy, not ground truth)").all(),
       "unlabelled external set is marked as proxy-labelled")
    ok("ensemble_present", any(str(s).startswith("ensemble_group") for s in df["seed"]))

    print("[27b] detector benchmark, beat-annotated external set (the INCART/SVDB case)")
    df2 = run_detector_benchmark(rows, data, {"annotated_ext": (X_ext, y_ext, rec_ext)},
                                 cfg, io, dev, n_boot=50, ensemble_size=2)
    # The table accumulates across external sets, so select this one, as the notebook
    # does when it groups by "external".
    ann = df2[df2["external"] == "annotated_ext"]
    ok("annotated_labels", len(ann) > 0 and (ann["external_labels"] == "beat annotations").all(),
       f"{len(ann)} annotated row(s); proxy rows for other sets kept separate")
    ok("both_external_sets_kept", set(df2["external"]) == {"synthetic_ext", "annotated_ext"},
       "resume preserved the earlier external set's rows")
    ok("stratified_present", ann["auroc_stratified"].notna().any() and
       ann["composition_bias"].notna().any(),
       "class-matched AUROC computed for every class, not normal-only")

    print("[26b] expired Part II budget: empty frame, no crash, no misleading summary")
    import time
    from experiments.revision_detectors import load_partial

    def _clear(io_):
        """Fresh detector tables on the SAME io, so the checkpoints stay reachable.
        (A separate ResultsIO would have no checkpoints at all, and every budget test
        below would pass for the wrong reason.)"""
        for n in ("revision_detector_benchmark_raw.csv",
                  "revision_detector_benchmark_summary.csv",
                  "revision_detector_benchmark_summary_PARTIAL.csv"):
            p = io_.path("tables", n)
            if p.exists():
                p.unlink()

    ext1 = {"synthetic_ext": (X_ext, None, rec_ext)}
    n_ckpt = len({r["experiment_id"] for r in rows
                  if not r.get("variant") and r["model"] != "SVM"})
    ok("checkpoints_exist", n_ckpt > 0 and all(
        io.checkpoint_path(r["experiment_id"]).with_suffix(".best.pt").exists()
        for r in rows if not r.get("variant") and r["model"] != "SVM"),
       f"{n_ckpt} checkpoint(s) reachable - the budget tests below are not vacuous")

    _clear(io)
    empty = run_detector_benchmark(rows, data, ext1, cfg, io, dev, n_boot=10,
                                   deadline=time.time() - 1)
    ok("expired_budget_empty", empty.empty and "external" in empty.columns,
       "this is the KeyError: 'external' crash from the 2026-10-16 Kaggle run")
    ok("empty_groupby_safe",
       len(empty.groupby(["external", "detector"])[["auroc_all"]].mean()) == 0,
       "downstream groupby works on the empty frame")
    ok("no_summary_on_empty",
       not io.path("tables", "revision_detector_benchmark_summary.csv").exists(),
       "no summary file written when nothing was scored")

    print("[26c] interrupted sweep: finished checkpoints are on disk, summary held back")
    _clear(io)
    full = run_detector_benchmark(rows, data, ext1, cfg, io, dev, n_boot=10,
                                  ensemble_size=2, resume=False)
    ok("full_sweep_complete", full.attrs.get("complete") is True and not full.empty,
       f"{len(full)} rows, {len(full.attrs['models_scored'])} checkpoints")
    ok("rows_flushed_to_disk", len(load_partial(io)) == len(full),
       "every row written to the raw CSV as the sweep ran")
    ok("final_summary_written",
       io.path("tables", "revision_detector_benchmark_summary.csv").exists(),
       "complete sweep writes the real summary")

    print("[26c2] a sweep missing some checkpoints is reported as PARTIAL")
    # Drop one checkpoint's rows, then re-run under an expired budget: that combination
    # cannot be rescored, so the sweep is incomplete and must say so.
    import pandas as _pd
    raw = load_partial(io)
    victim = sorted(set(raw["model"].astype(str) + "|" + raw["seed"].astype(str)))[0]
    vm, vs = victim.split("|")
    kept = raw[~((raw["model"].astype(str) == vm) & (raw["seed"].astype(str) == vs))]
    kept.to_csv(io.path("tables", "revision_detector_benchmark_raw.csv"), index=False)
    io.path("tables", "revision_detector_benchmark_summary.csv").unlink(missing_ok=True)
    partial = run_detector_benchmark(rows, data, ext1, cfg, io, dev, n_boot=10,
                                     ensemble_size=2, deadline=time.time() - 1, resume=True)
    ok("partial_flagged", partial.attrs.get("complete") is False,
       f"{len(partial)} rows kept, {vm} seed {vs} missing")
    ok("partial_summary_named_apart",
       io.path("tables", "revision_detector_benchmark_summary_PARTIAL.csv").exists()
       and not io.path("tables", "revision_detector_benchmark_summary.csv").exists(),
       "a partial summary cannot be mistaken for the final one")
    ok("partial_rows_preserved", len(load_partial(io)) == len(partial) and len(partial) > 0,
       "rows from the checkpoints that did finish survive the interruption")

    print("[26d] resume reuses saved rows instead of rescoring")
    _clear(io)
    full2 = run_detector_benchmark(rows, data, ext1, cfg, io, dev, n_boot=10,
                                   ensemble_size=2, resume=False)
    n_before = len(load_partial(io))
    again = run_detector_benchmark(rows, data, ext1, cfg, io, dev, n_boot=10,
                                   ensemble_size=2, deadline=time.time() - 1, resume=True)
    ok("resume_keeps_rows", len(again) >= n_before and n_before > 0,
       f"{n_before} row(s) carried forward under an expired budget, none rescored")
    ok("resume_no_rescoring", len(again.attrs.get("models_scored", [])) == 0,
       "no checkpoint re-loaded when every combination is already on disk")

    print("[26e] Part II budget is independent of the training deadline")
    _clear(io)
    TRAIN_DEADLINE = time.time() - 7200      # training budget long gone
    PART2_DEADLINE = time.time() + 900       # Part II budget fresh, as the notebook sets it
    indep = run_detector_benchmark(rows, data, ext1, cfg, io, dev, n_boot=10,
                                   ensemble_size=2, deadline=PART2_DEADLINE, resume=False)
    ok("part2_runs_after_training_budget",
       not indep.empty and time.time() > TRAIN_DEADLINE,
       "expired training deadline does not block Part II")
    _clear(io)

    print("[28] compute cost")
    cost = benchmark_model("ECGNet", build_model("ECGNet", cfg), dev, mc_samples=4,
                           ensemble_members=[build_model("ECGNet", cfg) for _ in range(2)],
                           batches=(1, 64))
    ok("cost_cell", len(cost) == 6 and all(r["ms_per_beat"] > 0 for r in cost),
       f"hw={hardware_report()['cpu'][:32]}")

    print("[29] run manifest serializes DataFrames, numpy and odd objects")
    import json as _json
    import pandas as _pd
    manifest = {
        # the exact shape that crashed the 2026-10-17 Kaggle run: `summary` had been
        # reassigned to a DataFrame by the section-26 cell
        "data_summary": _pd.DataFrame({"n_beats": [21892], "classes": [5]}),
        "detector_rows": full.to_dict("records"),
        "np_scalar": np.float32(0.4767), "np_array": np.arange(3),
        "not_finite": float("inf"), "nested": {"frame": _pd.DataFrame({"a": [1]})},
    }
    p = io.save_json(manifest, "logs", "manifest_serialization_check.json")
    back = _json.loads(p.read_text())
    ok("manifest_serializes", isinstance(back["data_summary"], list)
       and abs(back["np_scalar"] - 0.4767) < 1e-6      # float32 widens on round trip
       and back["not_finite"] is None
       and isinstance(back["nested"]["frame"], list),
       "DataFrame -> records, numpy -> python, inf -> null")
    ok("manifest_keeps_rows", len(back["detector_rows"]) == len(full),
       "detector rows survive the round trip")

    print(f"\nALL {len(OK)} PART II CHECKS PASSED")


if __name__ == "__main__":
    main()
