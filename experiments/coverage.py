"""Reviewer coverage report: which reviewer points have result files behind them.

Reads only files on disk, so it can also be run on its own after a run:
    python -m experiments.coverage /path/to/outputs
It never claims a manuscript-text point is answered; those are listed as WRITING.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

OK, PARTIAL, MISSING, WRITING = "DONE", "PARTIAL", "MISSING", "WRITING (manuscript text)"


def _read_csv(p: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:  # noqa: BLE001
        return None


def _read_json(p: Path):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def assess(results: Path) -> Tuple[List[Dict], Dict[str, str]]:
    t, lg, st = results / "tables", results / "logs", results / "statistics"
    ev: Dict[str, str] = {}

    det_full = (t / "revision_detector_benchmark_summary.csv").exists()
    det_part = (t / "revision_detector_benchmark_summary_PARTIAL.csv").exists()
    raw = _read_csv(t / "revision_detector_benchmark_raw.csv")
    ptb_rows = 0 if raw is None else int((raw["external"] == "PTB-XL").sum())
    det = OK if det_full else (PARTIAL if det_part or ptb_rows else MISSING)
    ev["detectors"] = f"{ptb_rows} PTB-XL rows in revision_detector_benchmark_raw.csv"

    ann = _read_json(lg / "revision_annotated_datasets.json") or {}
    ann_ok = {db: r for db, r in ann.items()
              if isinstance(r, dict) and r.get("beats", 0) > 0}
    ann_rows = 0 if raw is None else int(raw["external"].isin(["incart", "svdb"]).sum())
    if ann_ok and ann_rows and all(r.get("status") == "COMPLETE" for r in ann_ok.values()):
        annot = OK
    elif ann_ok:
        annot = PARTIAL
    else:
        annot = MISSING
    ev["annotated"] = (", ".join(f"{db}: {r.get('beats')} beats from "
                                 f"{r.get('n_records_completed')} records [{r.get('status')}]"
                                 for db, r in ann_ok.items())
                       or "; ".join(f"{db}: {r.get('status') if isinstance(r, dict) else r}"
                                    for db, r in ann.items()) or "no report file")
    ev["annotated"] += f"; {ann_rows} detector rows on INCART/SVDB"

    cost = OK if (t / "revision_compute_cost.csv").exists() and \
        (lg / "revision_hardware.json").exists() else MISSING
    classical = OK if (t / "revision_classical_baselines.csv").exists() else MISSING
    tvt = OK if (t / "revision_train_val_test_summary.csv").exists() else \
        (PARTIAL if (t / "revision_train_val_test_runs.csv").exists() else MISSING)
    fam_df = _read_csv(t / "revision_familiarity_nn_distance.csv")
    fam = MISSING if fam_df is None else (OK if (fam_df["space"] != "raw input").any() else PARTIAL)
    abl = OK if (st / "ablation_paired_tests.json").exists() else MISSING
    imb = OK if (st / "imbalance_strategy_selection.json").exists() else MISSING

    sec = _read_json(lg / "round2_sections.json") or {}

    def from_section(name: str, files: List[str]) -> str:
        """DONE only when the section finished AND its files exist."""
        st_ = (sec.get(name) or {}).get("status")
        have = all((t / f).exists() for f in files)
        if st_ == "FAILED":
            return "FAILED"
        if st_ == "COMPLETE" and have:
            return OK
        if st_ in ("PARTIAL", "RUNNING") or (have and st_ != "SKIPPED"):
            return PARTIAL
        return MISSING

    def both(*xs):
        if all(x == OK for x in xs):
            return OK
        if all(x == MISSING for x in xs):
            return MISSING
        return "FAILED" if "FAILED" in xs else PARTIAL

    hpo = from_section("32_hpo_intra", ["hpo_intra_trials.csv"])
    tuned = from_section("33_tuned_and_published_intra", ["round2_intra_summary.csv",
                                                           "round2_intra_paired.csv"])
    sngp = from_section("34_sngp_intra", ["round2_sngp_summary.csv", "round2_sngp_detection_raw.csv"])
    det_new = from_section("35_detectors_new_intra", ["round2_detector_benchmark_intra_raw.csv"])
    ds12 = from_section("36_ds12", ["round2_ds12_summary.csv", "round2_ds12_per_class.csv"])
    ds12_det = from_section("37_detectors_ds12", ["round2_detector_benchmark_ds12_raw.csv"])
    extcls = from_section("38_external_classification", ["round2_external_classification_summary.csv",
                                                         "round2_pseudolabel_broadcast_error.csv"])
    rr39 = from_section("39_rr_ds12", ["round3_ds12_summary.csv", "round3_ds12_per_class.csv",
                                       "round3_ds12_paired.csv"])
    rr40 = from_section("40_rr_shift_external", ["round3_detector_benchmark_rr_raw.csv",
                                                 "round3_external_classification_summary.csv"])
    ctrl = from_section("41_preprocessing_control", ["round3_preprocessing_control_raw.csv",
                                                     "round3_preprocessing_control_nn_distance.csv"])
    ev["sections"] = "; ".join(f"{k}: {v.get('status')}" + (f" ({v.get('detail')})" if v.get("detail") else "")
                              for k, v in sorted(sec.items())) or "Part III has not run"

    items = [
        ("R1.1", "Other uncertainty families incl. SNGP", both(det, sngp),
         "detector benchmark (sec 26) + SNGP (sec 34)"),
        ("R1.2", "Abnormal beats under shift; data-backed case against pseudo-labels",
         both(annot, extcls), "INCART/SVDB detection (27) + all-class accuracy and "
         "pseudo-label error (38)"),
        ("R1.3", "Self-citation; >=25% references from last 5 years", WRITING, "manuscript"),
        ("R1.4", "Inference time, memory, MC cost vs single pass, hardware", cost,
         "tables/revision_compute_cost.csv, logs/revision_hardware.json"),
        ("R2.1", "Why MIT-BIH, in more detail", WRITING, "manuscript (DS1/DS2 results support it)"),
        ("R2.2", "Comparison with other methods", both(classical, tuned, det_new),
         "classical (25), published Kachuee 2018 / Acharya 2017 (33, 35)"),
        ("R2.3", "Strengths and limitations vs other methods", WRITING, "manuscript"),
        ("R2.4", "Explain Fig 1, Fig 3, Fig 8 in text; more equations", WRITING, "manuscript"),
        ("R3.1/3.6", "Novelty beyond an evaluation protocol", WRITING,
         "framing: AUROC decomposition + detector benchmark results"),
        ("R3.2", "Benchmark against state of the art", both(det, tuned, sngp),
         "detectors (26, 35), SNGP (34), published classifiers (33)"),
        ("R3.3", "More than one external dataset", both(annot, extcls), "INCART / SVDB (27, 38)"),
        ("R3.4", "Evidence that the test set is 'more familiar'", both(fam, ds12),
         "nearest-neighbour familiarity (30) + intra- vs inter-patient gap (36)"),
        ("R3.5", "ECGNet underperforms; MC averaging no benefit", abl,
         "statistics/ablation_paired_tests.json (+ honest framing)"),
        ("R4.1", "Critical (not descriptive) literature review", WRITING, "manuscript"),
        ("R4.2", "Other architecture additions", abl, "ablation"),
        ("R4.3", "Training-set performance (overfitting)", tvt,
         "tables/revision_train_val_test_summary.csv"),
        ("R4.4", "Evidence of hyper-parameter tuning", both(hpo, tuned, classical),
         "validation search for every architecture (32), tuned vs default on fresh seeds (33)"),
        ("R4.5", "LogReg, Decision Tree, Random Forest, MLP", classical,
         "tables/revision_classical_baselines.csv"),
        ("Protocol", "Patient-independent (inter-patient) evaluation, DS1/DS2", both(ds12, ds12_det),
         "raw MIT-BIH DS1/DS2 (36), shift detection for those models (37)"),
        ("Protocol+RR", "Inter-patient model with RR intervals (S-beat detection on DS2)",
         both(rr39, rr40), "RR models on DS1/DS2 (39), under dataset shift (40)"),
        ("Control", "Preprocessing control for the intra-patient shift results", ctrl,
         "same MIT-BIH patients, Kaggle vs project preprocessing (41)"),
    ]
    return [dict(zip(("id", "point", "status", "evidence"), i)) for i in items], ev


def write_coverage(io_or_results, output_root: Optional[Path] = None) -> str:
    results = Path(getattr(io_or_results, "results", io_or_results))
    items, ev = assess(results)
    lines = [f"# Reviewer coverage - generated {datetime.now():%Y-%m-%d %H:%M}", "",
             "Status comes only from result files. WRITING items are answered in the "
             "manuscript text, not by an experiment.", "",
             "| Point | Request | Status | Evidence |", "|---|---|---|---|"]
    lines += [f"| {i['id']} | {i['point']} | **{i['status']}** | {i['evidence']} |" for i in items]
    lines += ["", "## Details", "", f"- Detector benchmark: {ev['detectors']}",
              f"- Annotated datasets: {ev['annotated']}",
              f"- Part III sections: {ev['sections']}", ""]
    for name, title in [("revision_classical_baselines.csv", "Classical baselines"),
                        ("revision_detector_benchmark_summary.csv", "Detector benchmark (complete)"),
                        ("revision_detector_benchmark_summary_PARTIAL.csv", "Detector benchmark (PARTIAL)"),
                        ("revision_compute_cost.csv", "Compute cost"),
                        ("revision_train_val_test_summary.csv", "Train / val / test"),
                        ("revision_familiarity_nn_distance.csv", "Familiarity"),
                        ("hpo_intra_trials.csv", "Hyper-parameter search, intra-patient"),
                        ("round2_intra_summary.csv", "Tuned and published models, intra-patient"),
                        ("round2_intra_paired.csv", "Seed-paired comparisons, intra-patient"),
                        ("round2_sngp_summary.csv", "SNGP"),
                        ("round2_ds12_summary.csv", "Inter-patient DS1/DS2"),
                        ("round2_ds12_per_class.csv", "Inter-patient DS2 per class"),
                        ("round2_intra_vs_inter_patient.csv", "Intra- vs inter-patient"),
                        ("round2_ds12_paired.csv", "Seed-paired comparisons, DS1/DS2"),
                        ("round2_external_classification_summary.csv", "INCART/SVDB all-class accuracy"),
                        ("round2_pseudolabel_broadcast_error.csv", "Pseudo-label error"),
                        ("round3_ds12_summary.csv", "RR models, DS1/DS2"),
                        ("round3_ds12_per_class.csv", "RR models, DS2 per class"),
                        ("round3_ds12_paired.csv", "RR models, seed-paired comparisons"),
                        ("round3_external_classification_summary.csv", "RR models, INCART/SVDB"),
                        ("round3_preprocessing_control_nn_distance.csv", "Preprocessing control")]:
        df = _read_csv(results / "tables" / name)
        if df is not None:
            lines += [f"### {title}", "```", df.round(4).to_string(index=False, max_rows=80), "```", ""]
    text = "\n".join(lines)
    for target in {results, Path(output_root) if output_root else results}:
        (Path(target) / "REVIEWER_COVERAGE.md").write_text(text)
    return text


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    res = root / "results" if (root / "results").is_dir() else root
    print(write_coverage(res, root))
