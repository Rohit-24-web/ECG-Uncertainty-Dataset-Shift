"""Integration check: sweeps -> aggregation -> statistics -> tables 1-7.

Runs on synthetic data with a tiny budget. Verifies the parts the sanity check
does not reach: multi-seed sweeps, resume behaviour, ablation aggregation,
paired statistics with Holm correction, and every publication table builder.

    python tests/integration_check.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_sweeps import (aggregate_by_model, rejection_hypothesis_test,
                                    run_ablation, run_multiseed, statistical_analysis)
from src.evaluation.tables import build_all_tables
from src.utils import ResultsIO, get_device, load_config, set_seed
from tests.sanity_check import make_synth_data, synth_dataset


def main() -> int:
    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg.training.epochs = 3
    cfg.training.patience = 99
    cfg.training.num_workers = 0
    cfg.uncertainty.mc_samples = 8
    cfg.experiment.seeds = [0, 1, 2, 3]

    device = get_device()
    set_seed(0, True)
    outdir = tempfile.mkdtemp(prefix="ecg_integration_")
    io = ResultsIO(outdir)
    print(f"outputs -> {outdir}\ndevice  -> {device}\n")

    data = make_synth_data(cfg, n_train=2000, n_val=400, n_test=600)
    X_ood, _ = synth_dataset(400, cfg.representation.input_length, seed=99, shift=0.45)

    print("[1] multi-seed sweep")
    rows = run_multiseed(data, cfg, io, device, X_ood=X_ood,
                         models=["ECGNet", "PlainCNN1D"], include_svm=True,
                         resume=False)
    assert len(rows) == 2 * 4 + 3, f"unexpected row count {len(rows)}"
    print(f"    {len(rows)} runs")

    print("\n[2] resume must skip completed runs")
    import io as _io
    import contextlib
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        rows2 = run_multiseed(data, cfg, io, device, X_ood=X_ood,
                              models=["ECGNet"], include_svm=False, resume=True)
    n_skip = buf.getvalue().count("[skip]")
    assert n_skip == len(cfg.experiment.seeds), f"expected 4 skips, got {n_skip}"
    print(f"    {n_skip}/4 runs skipped on re-run  OK")

    print("\n[3] ablation sweep (2 seeds x 5 variants)")
    abl = run_ablation(data, cfg, io, device, X_ood=X_ood, seeds=[0, 1], resume=False)
    agg_abl = aggregate_by_model(abl, key="variant")
    assert len(agg_abl) == 5, f"expected 5 variants, got {list(agg_abl)}"
    for v, a in agg_abl.items():
        print(f"    {v:<26} macroF1 {a['macro_f1']['mean']:.4f} "
              f"+/- {a['macro_f1']['std']:.4f}")

    print("\n[4] aggregation")
    agg = aggregate_by_model(rows, key="model")
    for name, a in agg.items():
        e = a["macro_f1"]
        print(f"    {name:<12} macroF1 {e['mean']:.4f} +/- {e['std']:.4f} "
              f"CI[{e['ci95_low']:.4f},{e['ci95_high']:.4f}] n={e['n']}")

    print("\n[5] paired statistics")
    st = statistical_analysis(rows, io, metric="macro_f1")
    assert "comparisons" in st and st["comparisons"], st
    for c in st["comparisons"].values():
        assert "holm_adjusted_p" in c and "cohens_dz" in c
        assert "differences_plausibly_normal" in c

    print("\n[6] rejection hypothesis")
    rh = rejection_hypothesis_test(rows, io)
    assert "supported" in rh and "mean_gain" in rh

    print("\n[7] publication tables")
    discovery = {"ptbxl": {"sampling_rates_observed": [500]}}
    best = io.load_json("logs", f"{rows[0]['experiment_id']}_result.json")
    tables = build_all_tables(discovery, data.summary(),
                              {"n_beats": len(X_ood), "n_records_used": 80},
                              cfg, io, agg, agg_abl, best)
    for k, df in tables.items():
        assert not df.empty, f"{k} is empty"
        assert df.notna().all().all(), f"{k} contains NaN (should be 'n/a' strings)"
        print(f"    {k}: {df.shape[0]} rows x {df.shape[1]} cols")
    n_csv = len(list((io.results / "tables").glob("*.csv")))
    n_tex = len(list((io.results / "tables").glob("*.tex")))
    print(f"    {n_csv} CSV, {n_tex} LaTeX files written")
    assert n_tex == 7, f"expected 7 LaTeX tables, got {n_tex}"

    print("\n" + "=" * 62)
    print("INTEGRATION CHECK PASSED")
    print("=" * 62)
    print("\nTable 2 preview:")
    print(tables["table2"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
