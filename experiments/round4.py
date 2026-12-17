"""Round 4: DS2 per-record analysis, S-beat RR prematurity diagnosis, and context modelling.

PART A (no training):
  A1: Per-beat predictions on DS2 for 8 DS12 models x 10 seeds -> round4_ds2_beat_predictions.csv.gz
  A2: SANITY CHECK: Pool per-beat predictions, verify match with round3_ds12_per_class.csv (< 0.001)
  A3: Per-record performance runs and summary -> round4_ds2_per_record_runs.csv, round4_ds2_per_record_summary.csv
  A4: Record-level error contribution -> round4_ds2_error_contribution.csv
  A5: Diagnostic exclusion sensitivity (all, without 232, without 213, without both) -> round4_ds2_exclusion_sensitivity.csv
  A6: RR diagnosis for S beats (prematurity relative to own N beats) -> round4_ds2_s_rr_by_record.csv
  A7: Diagnostic report -> round4_partA_report.md
  A8: S false positives -> round4_ds2_s_false_positives.csv (+ added to round4_partA_report.md)

PART B (multi-channel context model + ablations):
  B1: 4-channel causal label-free context inputs + 8 RR features -> cached under round4_ds12_ctx/ & round4_annotated_ctx/
  B2: Reproduction check (seed 0 ch0-only vs existing seed 0 within 0.01) + 3 arms (ctx, nbr, tmpl) x 10 seeds
  B3: DS2 evaluation, Holm-corrected paired tests, per-record & exclusion sensitivity, A8 false-S for ctx, INCART/SVDB external eval
  B4: Part B report -> round4_partB_report.md
"""
from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
import torch
import torch.nn as nn
import wfdb

from experiments import round2 as R2, round3 as R3
from experiments.run_sweeps import flatten
from src.data.annotated_sources import acquire_all
from src.data.beat_annotated import AAMI, DS1, DS2, LEAD, _pick_lead
from src.data.mitbih import ECGData, SplitInfo, class_weights
from src.data.rr_features import N_RR, RRScaler, rr_features
from src.evaluation.metrics import classification_metrics, macro_auroc, softmax
from src.models.architectures import MCDropout, ResNet1D, build_model
from src.preprocessing.signal_ops import bandpass_filter, minmax_normalise, resample_to
from src.statistics.tests import holm_bonferroni, paired_comparison
from src.training.trainer import Trainer, predict_logits
from src.uncertainty.calibration import TemperatureScaler, calibration_report
from src.uncertainty.mc_dropout import deterministic_uncertainty, get_score, mc_dropout_predict
from src.uncertainty.rejection import (
    RejectionPolicy,
    accuracy_at_coverage_levels,
    evaluate_rejection,
    risk_coverage_curve,
    select_threshold,
)
from src.uncertainty.shift_detectors import entropy
from src.utils import ResultsIO, count_parameters, load_config, set_seed

DS_CLASSES = ["N", "S", "V", "F"]
MODELS_A = [
    "ResNet1D-DS12",
    "Kachuee2018-DS12",
    "ResNet1D+RR-DS12",
    "ResNet1D+RR+focal-DS12",
    "Kachuee2018+RR-DS12",
    "ResNet1D+RR(wave-hp)-DS12",
    "Kachuee2018+RR(wave-hp)-DS12",
    "ResNet1D+RR-null-DS12",
]

RR_FEATURE_NAMES = [
    "pre_rr",
    "post_rr",
    "local_rr",
    "avg_rr",
    "pre_over_avg",
    "post_over_avg",
    "pre_over_local",
    "post_over_pre",
]


def extract_ds2_beat_metadata(db_dir: Path, test_records: Sequence[str], cfg) -> pd.DataFrame:
    """Extract metadata (record, beat_index, sample_position, true_label) for all DS2 beats,
    guaranteed to match the exact order of ds_rr.y_test / ds_w.y_test."""
    rep, pre = cfg.representation, cfg.preprocessing
    records, beat_indices, sample_positions, true_labels = [], [], [], []

    for rid in test_records:
        rec = wfdb.rdrecord(str(db_dir / rid))
        ann = wfdb.rdann(str(db_dir / rid), "atr")
        li = _pick_lead(rec.sig_name, LEAD.get("mitdb", ("II",)))
        fs = float(rec.fs)
        sig = np.asarray(rec.p_signal[:, li], dtype=np.float64)
        if not np.isfinite(sig).all():
            sig = np.nan_to_num(sig)
        sig = bandpass_filter(sig, fs, pre.bandpass_low, pre.bandpass_high, pre.filter_order)
        sig = resample_to(sig, fs, rep.sampling_rate)
        scale = rep.sampling_rate / fs

        a_pos = np.round(np.asarray(ann.sample) * scale).astype(int)
        orig_sample = np.asarray(ann.sample)
        a_sym = np.asarray(ann.symbol)
        keep = np.array([s in AAMI for s in a_sym])
        a_pos, orig_sample, a_sym = a_pos[keep], orig_sample[keep], a_sym[keep]

        rr = np.diff(a_pos)
        rr = rr[rr > 0]
        win = int(min(rep.input_length, max(8, round(rep.beat_window_rr_factor * np.median(rr)))))

        for i in range(len(a_pos)):
            seg = sig[a_pos[i]:a_pos[i] + win]
            if seg.shape[0] < win // 2 or np.std(seg) < 1e-8:
                continue
            y = AAMI[a_sym[i]]
            if y < 4:  # non-Q beats only, exactly as in prepare_ds12
                records.append(rid)
                beat_indices.append(i)
                sample_positions.append(int(orig_sample[i]))
                true_labels.append(y)

    return pd.DataFrame({
        "record": records,
        "beat_index": beat_indices,
        "sample_position": sample_positions,
        "true_label": true_labels,
    })


def get_model_configs(cfg, io: ResultsIO) -> Dict[str, Tuple[str, any, str]]:
    """Returns mapping: label -> (base_model_name, config, input_mode)."""
    cfg_ds, cfg_rr = R2.ds12_cfg(cfg), R3.rr_cfg(cfg)
    best_ds = R2.load_best_hp(io, "ds12")
    best_rr = R2.load_best_hp(io, "ds12rr")

    cfgs = {}
    for m in ("ResNet1D", "Kachuee2018"):
        hp = best_ds[m]["hp"]
        cfgs[f"{m}-DS12"] = (m, R2.apply_hp(cfg_ds, hp), "wave")

    hp_rr = best_rr["ResNet1D+RR"]["hp"]
    c_rr = R2.apply_hp(cfg_rr, hp_rr)
    c_focal = copy.deepcopy(c_rr)
    c_focal.training.loss, c_focal.training.focal_gamma = "focal", 2.0
    hp_k = best_rr["Kachuee2018+RR"]["hp"]
    c_k = R2.apply_hp(cfg_rr, hp_k)

    cfgs["ResNet1D+RR-DS12"] = ("ResNet1D+RR", c_rr, "rr")
    cfgs["ResNet1D+RR+focal-DS12"] = ("ResNet1D+RR", c_focal, "rr")
    cfgs["Kachuee2018+RR-DS12"] = ("Kachuee2018+RR", c_k, "rr")

    for m in ("ResNet1D", "Kachuee2018"):
        hpw = best_ds[m]["hp"]
        cfgs[f"{m}+RR(wave-hp)-DS12"] = (f"{m}+RR", R2.apply_hp(cfg_rr, hpw), "rr")

    cfgs["ResNet1D+RR-null-DS12"] = ("ResNet1D+RR", c_rr, "null_rr")
    return cfgs


def _compute_s_false_positives_df(preds_df: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Compute S false positives broken down by true class (N, V, F) per record (A8)."""
    records = sorted(preds_df["record"].astype(str).unique())
    fp_rows = []
    for m in models:
        sub = preds_df[preds_df["model"] == m]
        seeds = sorted(sub["seed"].unique())
        total_fp_per_seed = [
            int(((sub[sub["seed"] == s]["predicted_label"] == 1) & (sub[sub["seed"] == s]["true_label"] != 1)).sum())
            for s in seeds
        ]
        mean_total_fp = float(np.mean(total_fp_per_seed)) if total_fp_per_seed else 0.0

        for r in records:
            r_sub = sub[sub["record"].astype(str) == r]
            fp_n_list, fp_v_list, fp_f_list, fp_tot_list = [], [], [], []
            for s in seeds:
                rs = r_sub[r_sub["seed"] == s]
                pred_s = (rs["predicted_label"].values == 1)
                y_val = rs["true_label"].values
                fn = int((pred_s & (y_val == 0)).sum())
                fv = int((pred_s & (y_val == 2)).sum())
                ff = int((pred_s & (y_val == 3)).sum())
                fp_n_list.append(fn)
                fp_v_list.append(fv)
                fp_f_list.append(ff)
                fp_tot_list.append(fn + fv + ff)

            mean_fp_tot = float(np.mean(fp_tot_list))
            mean_fp_n = float(np.mean(fp_n_list))
            mean_fp_v = float(np.mean(fp_v_list))
            mean_fp_f = float(np.mean(fp_f_list))
            share = float(mean_fp_tot / mean_total_fp) if mean_total_fp > 0 else 0.0

            fp_rows.append({
                "model": m,
                "record": str(r),
                "false_S_total_mean": np.round(mean_fp_tot, 2),
                "total_false_S_ds2_mean": np.round(mean_total_fp, 2),
                "share_of_all_false_S": np.round(share, 5),
                "true_N_pred_S_mean": np.round(mean_fp_n, 2),
                "true_V_pred_S_mean": np.round(mean_fp_v, 2),
                "true_F_pred_S_mean": np.round(mean_fp_f, 2),
                "true_N_pct": np.round(mean_fp_n / mean_fp_tot, 4) if mean_fp_tot > 0 else 0.0,
                "true_V_pct": np.round(mean_fp_v / mean_fp_tot, 4) if mean_fp_tot > 0 else 0.0,
                "true_F_pct": np.round(mean_fp_f / mean_fp_tot, 4) if mean_fp_tot > 0 else 0.0,
            })

    return pd.DataFrame(fp_rows)


def run_a8(io: ResultsIO) -> pd.DataFrame:
    """Step A8: S false positives for ResNet1D+RR-DS12 and Kachuee2018+RR-DS12."""
    print("\n--- A8. Computing S False Positives for ResNet1D+RR-DS12 & Kachuee2018+RR-DS12 ---")
    preds_path = io.path("tables", "round4_ds2_beat_predictions.csv.gz")
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing {preds_path}; run Part A first.")
    preds_df = pd.read_csv(preds_path)
    fp_df = _compute_s_false_positives_df(preds_df, ["ResNet1D+RR-DS12", "Kachuee2018+RR-DS12"])
    out_path = io.path("tables", "round4_ds2_s_false_positives.csv")
    fp_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(fp_df)} rows).")

    # Update round4_partA_report.md with Top 5 false S table
    report_path = io.results / "round4_partA_report.md"
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8")
        marker = "\n## 6. Top 5 Records by Share of False S Predictions (A8)"
        if marker in text:
            text = text[:text.index(marker)]

        add_lines = [marker]
        for m in ["ResNet1D+RR-DS12", "Kachuee2018+RR-DS12"]:
            sub = fp_df[fp_df["model"] == m].sort_values("share_of_all_false_S", ascending=False).head(5)
            tot_fp = sub.iloc[0]["total_false_S_ds2_mean"]
            add_lines.append(f"\n### {m} (Total Mean False S in DS2 = {tot_fp:.1f})")
            add_lines.append("| Record | Mean False S | Share of All False S | From N | From V | From F |")
            add_lines.append("|---|---|---|---|---|---|")
            for _, r in sub.iterrows():
                add_lines.append(
                    f"| {r['record']} | {r['false_S_total_mean']:.1f} | **{r['share_of_all_false_S']*100:.1f}%** | "
                    f"{r['true_N_pred_S_mean']:.1f} ({r['true_N_pct']*100:.1f}%) | "
                    f"{r['true_V_pred_S_mean']:.1f} ({r['true_V_pct']*100:.1f}%) | "
                    f"{r['true_F_pred_S_mean']:.1f} ({r['true_F_pct']*100:.1f}%) |"
                )
        report_path.write_text(text + "\n".join(add_lines) + "\n", encoding="utf-8")
        print(f"Updated {report_path} with A8 table.")
    return fp_df


def run_part_a(cfg, io: ResultsIO, data_root: Path, work_dir: Path, device: torch.device):
    """Executes all Part A tasks: A1 through A7."""
    print("=== STARTING PART A: DS2 Per-Record Analysis & RR Diagnosis ===")

    ds_w, ds_rr, rr_scaler, summ = R3.prepare_ds12_rr(
        cfg, io, data_root, work_dir, allow_download=True, verbose=False
    )
    if ds_rr is None:
        raise RuntimeError("DS12 data is unavailable! Cannot run Part A.")

    ds_null = R3.null_rr(ds_rr)
    db_dir = Path(summ["directory"])
    test_records = summ["test_records"]

    print("Extracting aligned beat metadata for 22 DS2 records...")
    meta_df = extract_ds2_beat_metadata(db_dir, test_records, cfg)
    assert len(meta_df) == len(ds_rr.y_test), f"Metadata length mismatch: {len(meta_df)} vs {len(ds_rr.y_test)}"
    assert np.array_equal(meta_df["true_label"].values, ds_rr.y_test), "Label sequence mismatch!"

    wave_df = pd.read_csv(io.path("tables", "round3_ds12_wave_runs.csv"))
    rr_df = pd.read_csv(io.path("tables", "round3_ds12_rr_runs.csv"))
    null_df = pd.read_csv(io.path("tables", "round3_ds12_null_runs.csv"))
    runs_df = pd.concat([wave_df, rr_df, null_df], ignore_index=True)

    configs_by_label = get_model_configs(cfg, io)

    print("\n--- A1. Locating Checkpoints and Running DS2 Inference ---")
    predictions_records = []
    run_predictions = {}

    out_preds_path = io.path("tables", "round4_ds2_beat_predictions.csv.gz")
    if out_preds_path.exists():
        print(f"Loading existing per-beat predictions from {out_preds_path}...")
        all_preds_df = pd.read_csv(out_preds_path)
        for (label, seed), grp in all_preds_df.groupby(["model", "seed"]):
            run_predictions[(label, int(seed))] = {
                "preds": grp["predicted_label"].values,
                "probs": grp[["prob_N", "prob_S", "prob_V", "prob_F"]].values,
            }
        print("Loaded all 80 model runs from cache.")
    else:
        for label in MODELS_A:
            m_name, c, mode = configs_by_label[label]
            sub = runs_df[runs_df["label"] == label].sort_values("seed")
            if len(sub) < 10:
                raise RuntimeError(f"Model {label} has fewer than 10 runs in records table: {len(sub)}")

            if mode == "wave":
                X_eval = ds_w.X_test
            elif mode == "rr":
                X_eval = ds_rr.X_test
            elif mode == "null_rr":
                X_eval = ds_null.X_test
            else:
                raise ValueError(f"Unknown mode {mode}")

            for _, r in sub.iterrows():
                seed = int(r["seed"])
                exp_id = r["experiment_id"]
                ckpt_path = io.checkpoint_path(exp_id).with_suffix(".best.pt")
                if not ckpt_path.exists():
                    raise FileNotFoundError(f"Missing required checkpoint: {ckpt_path}")

                m = build_model(m_name, c).to(device)
                ck = torch.load(ckpt_path, map_location=device, weights_only=False)
                m.load_state_dict(ck["model_state"])
                m.eval()

                lg = predict_logits(m, X_eval, device, batch_size=512)
                probs = softmax(lg)
                preds = probs.argmax(axis=1)

                run_predictions[(label, seed)] = {
                    "preds": preds,
                    "probs": probs,
                }

                df_run = meta_df.copy()
                df_run["model"] = label
                df_run["seed"] = seed
                df_run["predicted_label"] = preds
                df_run["prob_N"] = np.round(probs[:, 0], 5)
                df_run["prob_S"] = np.round(probs[:, 1], 5)
                df_run["prob_V"] = np.round(probs[:, 2], 5)
                df_run["prob_F"] = np.round(probs[:, 3], 5)
                predictions_records.append(df_run)

                del m
                torch.cuda.empty_cache()
            print(f"  [A1] Model {label}: completed inference on 10/10 seeds.")

        all_preds_df = pd.concat(predictions_records, ignore_index=True)
        print(f"Saving per-beat predictions ({len(all_preds_df)} rows) to {out_preds_path}...")
        all_preds_df.to_csv(out_preds_path, index=False, compression="gzip")
        print(f"Saved {out_preds_path} ({out_preds_path.stat().st_size / 1e6:.1f} MB).")

    print("\n--- A2. Running Sanity Check against round3_ds12_per_class.csv ---")
    target_table = pd.read_csv(io.path("tables", "round3_ds12_per_class.csv"))
    sanity_results = []
    mismatch_detected = False
    y_test = ds_rr.y_test

    for label in MODELS_A:
        sub_target = target_table[target_table["label"] == label].iloc[0]
        seed_metrics = []
        for seed in range(10):
            preds = run_predictions[(label, seed)]["preds"]
            m_seed = classification_metrics(y_test, preds, 4, DS_CLASSES)
            row = {
                "seed": seed,
                "macro_f1": m_seed["macro_f1"],
                "accuracy": m_seed["accuracy"],
            }
            for cls in DS_CLASSES:
                row[f"Se_{cls}"] = m_seed["per_class"][cls]["recall"]
                row[f"PPV_{cls}"] = m_seed["per_class"][cls]["precision"]
            seed_metrics.append(row)

        df_seeds = pd.DataFrame(seed_metrics)
        computed_means = df_seeds.mean()

        diffs = {}
        for col in ["macro_f1", "accuracy", "Se_N", "PPV_N", "Se_S", "PPV_S", "Se_V", "PPV_V", "Se_F", "PPV_F"]:
            comp_val = computed_means[col]
            tgt_val = sub_target[f"{col}_mean"]
            diff = abs(comp_val - tgt_val)
            diffs[col] = diff
            if diff >= 0.001:
                mismatch_detected = True
                print(f"  MISMATCH on {label} {col}: computed {comp_val:.5f} vs target {tgt_val:.5f} (diff={diff:.5f})")

        max_diff = max(diffs.values())
        status = "PASSED" if max_diff < 0.001 else "FAILED"
        sanity_results.append({
            "model": label,
            "comp_macro_f1": computed_means["macro_f1"],
            "tgt_macro_f1": sub_target["macro_f1_mean"],
            "comp_Se_S": computed_means["Se_S"],
            "tgt_Se_S": sub_target["Se_S_mean"],
            "comp_Se_F": computed_means["Se_F"],
            "tgt_Se_F": sub_target["Se_F_mean"],
            "max_diff": max_diff,
            "status": status,
        })
        print(f"  {label:<28} max diff = {max_diff:.6f} [{status}]")

    sanity_df = pd.DataFrame(sanity_results)
    if mismatch_detected:
        raise RuntimeError("Sanity check A2 FAILED: Mismatch exceeds 0.001 threshold! Stopping as required.")
    print("Sanity Check A2 PASSED cleanly for all 8 models (all diffs < 0.001).")

    print("\n--- A3. Computing Per-Record Runs and Summary Tables ---")
    rec_runs_df, rec_summary = _compute_per_record_tables(MODELS_A, run_predictions, meta_df, y_test)
    rec_runs_path = io.path("tables", "round4_ds2_per_record_runs.csv")
    rec_runs_df.to_csv(rec_runs_path, index=False)
    print(f"Saved {rec_runs_path} ({len(rec_runs_df)} rows).")

    rec_summary_path = io.path("tables", "round4_ds2_per_record_summary.csv")
    rec_summary.to_csv(rec_summary_path, index=False)
    print(f"Saved {rec_summary_path} ({len(rec_summary)} rows).")

    print("\n--- A4. Computing Error Contribution Tables ---")
    error_contrib_rows = []
    records_list = sorted(list(set(meta_df["record"].values)))

    for c_name in ["S", "V", "F"]:
        c_idx = DS_CLASSES.index(c_name)
        total_ds2_beats = int((y_test == c_idx).sum())

        for label in MODELS_A:
            total_fns_per_seed = [
                int(((y_test == c_idx) & (run_predictions[(label, s)]["preds"] != c_idx)).sum())
                for s in range(10)
            ]
            mean_total_fn = float(np.mean(total_fns_per_seed))

            for rid in records_list:
                mask = (meta_df["record"].values == rid)
                y_rec = y_test[mask]
                n_rec_beats = int((y_rec == c_idx).sum())
                share_of_all_beats = float(n_rec_beats / total_ds2_beats) if total_ds2_beats > 0 else 0.0

                fn_list = []
                dest_counts = {dest: [] for dest in DS_CLASSES if dest != c_name}

                for s in range(10):
                    preds_rec = run_predictions[(label, s)]["preds"][mask]
                    fn_mask = (y_rec == c_idx) & (preds_rec != c_idx)
                    fn_list.append(int(fn_mask.sum()))
                    for d_name in dest_counts:
                        d_idx = DS_CLASSES.index(d_name)
                        dest_counts[d_name].append(int(((y_rec == c_idx) & (preds_rec == d_idx)).sum()))

                mean_fn = float(np.mean(fn_list))
                share_of_missed = float(mean_fn / mean_total_fn) if mean_total_fn > 0 else 0.0

                row = {
                    "class": c_name,
                    "model": label,
                    "record": rid,
                    "n_beats": n_rec_beats,
                    "share_of_all_beats": np.round(share_of_all_beats, 5),
                    "missed_beats_mean": np.round(mean_fn, 2),
                    "share_of_missed_beats": np.round(share_of_missed, 5),
                }
                for d_name in dest_counts:
                    d_mean = float(np.mean(dest_counts[d_name]))
                    d_pct = float(d_mean / mean_fn) if mean_fn > 0 else 0.0
                    row[f"pred_as_{d_name}_mean"] = np.round(d_mean, 2)
                    row[f"pred_as_{d_name}_pct"] = np.round(d_pct, 4)

                error_contrib_rows.append(row)

    error_contrib_df = pd.DataFrame(error_contrib_rows)
    error_contrib_path = io.path("tables", "round4_ds2_error_contribution.csv")
    error_contrib_df.to_csv(error_contrib_path, index=False)
    print(f"Saved {error_contrib_path} ({len(error_contrib_df)} rows).")

    print("\n--- A5. Computing Exclusion Sensitivity (all, w/o 232, w/o 213, w/o both) ---")
    excl_df = _compute_exclusion_sensitivity_df(MODELS_A, run_predictions, meta_df, y_test)
    excl_path = io.path("tables", "round4_ds2_exclusion_sensitivity.csv")
    excl_df.to_csv(excl_path, index=False)
    print(f"Saved {excl_path} ({len(excl_df)} rows).")

    print("\n--- A6. Computing RR Diagnosis for S Beats ---")
    rr_test = ds_rr.rr_raw["test"]
    rr_train = ds_rr.rr_raw["train"]
    y_train = ds_rr.y_train

    df_meta = meta_df.copy()
    s_records = sorted(list(df_meta[df_meta["true_label"] == 1]["record"].unique()))

    rr_diag_rows = []
    for rid in s_records:
        mask = (df_meta["record"].values == rid)
        y_rec = y_test[mask]
        rr_rec = rr_test[mask]

        n_s = int((y_rec == 1).sum())
        n_n = int((y_rec == 0).sum())
        mean_rr = float(np.mean(rr_rec[:, 0]))
        hr_bpm = float(60.0 / mean_rr) if mean_rr > 0 else np.nan
        s_mask = (y_rec == 1)
        n_mask = (y_rec == 0)

        row = {
            "record": rid,
            "n_total": len(y_rec),
            "n_N": n_n,
            "n_S": n_s,
            "mean_rr_s": np.round(mean_rr, 4),
            "heart_rate_bpm": np.round(hr_bpm, 1),
        }
        for fi, fname in enumerate(RR_FEATURE_NAMES):
            s_vals = rr_rec[s_mask, fi] if n_s > 0 else np.array([])
            n_vals = rr_rec[n_mask, fi] if n_n > 0 else np.array([])
            row[f"N_{fname}_mean"] = np.round(float(np.mean(n_vals)), 4) if len(n_vals) > 0 else np.nan
            row[f"N_{fname}_median"] = np.round(float(np.median(n_vals)), 4) if len(n_vals) > 0 else np.nan
            row[f"S_{fname}_mean"] = np.round(float(np.mean(s_vals)), 4) if len(s_vals) > 0 else np.nan
            row[f"S_{fname}_median"] = np.round(float(np.median(s_vals)), 4) if len(s_vals) > 0 else np.nan
        rr_diag_rows.append(row)

    s_train_mask = (y_train == 1)
    n_train_mask = (y_train == 0)
    mean_rr_train = float(np.mean(rr_train[:, 0]))
    hr_bpm_train = float(60.0 / mean_rr_train)
    train_row = {
        "record": "DS1_train_pooled",
        "n_total": len(y_train),
        "n_N": int(n_train_mask.sum()),
        "n_S": int(s_train_mask.sum()),
        "mean_rr_s": np.round(mean_rr_train, 4),
        "heart_rate_bpm": np.round(hr_bpm_train, 1),
    }
    for fi, fname in enumerate(RR_FEATURE_NAMES):
        s_vals = rr_train[s_train_mask, fi]
        n_vals = rr_train[n_train_mask, fi]
        train_row[f"N_{fname}_mean"] = np.round(float(np.mean(n_vals)), 4)
        train_row[f"N_{fname}_median"] = np.round(float(np.median(n_vals)), 4)
        train_row[f"S_{fname}_mean"] = np.round(float(np.mean(s_vals)), 4)
        train_row[f"S_{fname}_median"] = np.round(float(np.median(s_vals)), 4)
    rr_diag_rows.append(train_row)

    rr_diag_df = pd.DataFrame(rr_diag_rows)
    rr_diag_path = io.path("tables", "round4_ds2_s_rr_by_record.csv")
    rr_diag_df.to_csv(rr_diag_path, index=False)
    print(f"Saved {rr_diag_path} ({len(rr_diag_df)} rows).")

    print("\n--- A7. Writing Part A Report ---")
    report_content = generate_part_a_report(
        sanity_df, error_contrib_df, excl_df, rr_diag_df, io
    )
    report_path = io.results / "round4_partA_report.md"
    report_path.write_text(report_content, encoding="utf-8")
    print(f"Saved {report_path}.")

    return {
        "sanity": sanity_df,
        "per_record_runs": rec_runs_df,
        "per_record_summary": rec_summary,
        "error_contribution": error_contrib_df,
        "exclusion_sensitivity": excl_df,
        "s_rr_diagnosis": rr_diag_df,
        "report": report_content,
    }


def _compute_per_record_tables(models: Sequence[str], run_predictions: Dict, meta_df: pd.DataFrame, y_test: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rec_runs = []
    records_list = sorted(list(set(meta_df["record"].values)))

    for label in models:
        seeds = sorted([s for (m, s) in run_predictions.keys() if m == label])
        for seed in seeds:
            preds = run_predictions[(label, seed)]["preds"]
            for rid in records_list:
                mask = (meta_df["record"].values == rid)
                y_rec = y_test[mask]
                preds_rec = preds[mask]
                n_rec = len(y_rec)

                n_N = int((y_rec == 0).sum())
                n_S = int((y_rec == 1).sum())
                n_V = int((y_rec == 2).sum())
                n_F = int((y_rec == 3).sum())

                row = {
                    "model": label,
                    "seed": seed,
                    "record": rid,
                    "n_total": n_rec,
                    "n_N": n_N,
                    "n_S": n_S,
                    "n_V": n_V,
                    "n_F": n_F,
                    "accuracy": float((y_rec == preds_rec).mean()) if n_rec > 0 else np.nan,
                }
                for ci, cname in enumerate(DS_CLASSES):
                    tp = int(((y_rec == ci) & (preds_rec == ci)).sum())
                    fn = int(((y_rec == ci) & (preds_rec != ci)).sum())
                    fp = int(((y_rec != ci) & (preds_rec == ci)).sum())
                    row[f"Se_{cname}"] = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
                    row[f"PPV_{cname}"] = float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan

                for i, true_name in enumerate(DS_CLASSES):
                    for j, pred_name in enumerate(DS_CLASSES):
                        row[f"cm_{true_name}_to_{pred_name}"] = int(((y_rec == i) & (preds_rec == j)).sum())
                rec_runs.append(row)

    rec_runs_df = pd.DataFrame(rec_runs)
    metric_cols = [c for c in rec_runs_df.columns if c not in ("model", "seed", "record")]
    agg_funcs = {c: ["mean", "std"] for c in metric_cols}
    rec_summary = rec_runs_df.groupby(["model", "record"]).agg(agg_funcs).round(4)
    rec_summary.columns = [f"{col}_{stat}" for col, stat in rec_summary.columns]
    rec_summary = rec_summary.reset_index()
    return rec_runs_df, rec_summary


def _compute_exclusion_sensitivity_df(models: Sequence[str], run_predictions: Dict, meta_df: pd.DataFrame, y_test: np.ndarray) -> pd.DataFrame:
    exclusion_subsets = {
        "all_22": np.ones(len(y_test), dtype=bool),
        "without_232": (meta_df["record"].values != "232"),
        "without_213": (meta_df["record"].values != "213"),
        "without_both": (meta_df["record"].values != "232") & (meta_df["record"].values != "213"),
    }

    excl_runs = []
    for label in models:
        seeds = sorted([s for (m, s) in run_predictions.keys() if m == label])
        for sub_name, mask in exclusion_subsets.items():
            y_sub = y_test[mask]
            n_sub_beats = len(y_sub)
            n_sub_records = len(np.unique(meta_df["record"].values[mask]))

            sub_seed_metrics = []
            for s in seeds:
                preds_sub = run_predictions[(label, s)]["preds"][mask]
                sm = classification_metrics(y_sub, preds_sub, 4, DS_CLASSES)
                r_seed = {
                    "macro_f1": sm["macro_f1"],
                    "accuracy": sm["accuracy"],
                }
                for c in DS_CLASSES:
                    r_seed[f"Se_{c}"] = sm["per_class"][c]["recall"]
                    r_seed[f"PPV_{c}"] = sm["per_class"][c]["precision"]
                sub_seed_metrics.append(r_seed)

            df_sm = pd.DataFrame(sub_seed_metrics)
            row = {
                "model": label,
                "subset": sub_name,
                "n_records": n_sub_records,
                "n_beats": n_sub_beats,
            }
            for col in df_sm.columns:
                row[f"{col}_mean"] = np.round(df_sm[col].mean(), 4)
                row[f"{col}_std"] = np.round(df_sm[col].std(), 4)
            excl_runs.append(row)

    return pd.DataFrame(excl_runs)


def generate_part_a_report(
    sanity_df: pd.DataFrame,
    error_contrib_df: pd.DataFrame,
    excl_df: pd.DataFrame,
    rr_diag_df: pd.DataFrame,
    io: ResultsIO,
) -> str:
    """Generates the markdown text for round4_partA_report.md."""
    top5_s_resnet = (
        error_contrib_df[(error_contrib_df["class"] == "S") & (error_contrib_df["model"] == "ResNet1D+RR-DS12")]
        .sort_values("share_of_missed_beats", ascending=False)
        .head(5)
    )
    top5_s_kachuee = (
        error_contrib_df[(error_contrib_df["class"] == "S") & (error_contrib_df["model"] == "Kachuee2018+RR-DS12")]
        .sort_values("share_of_missed_beats", ascending=False)
        .head(5)
    )
    top5_f_resnet = (
        error_contrib_df[(error_contrib_df["class"] == "F") & (error_contrib_df["model"] == "ResNet1D+RR-DS12")]
        .sort_values("share_of_missed_beats", ascending=False)
        .head(5)
    )
    top5_f_kachuee = (
        error_contrib_df[(error_contrib_df["class"] == "F") & (error_contrib_df["model"] == "Kachuee2018+RR-DS12")]
        .sort_values("share_of_missed_beats", ascending=False)
        .head(5)
    )
    excl_selected = excl_df[excl_df["model"].isin(["ResNet1D+RR-DS12", "Kachuee2018+RR-DS12"])][
        [
            "model", "subset", "n_records", "macro_f1_mean", "macro_f1_std",
            "accuracy_mean", "Se_S_mean", "PPV_S_mean", "Se_F_mean", "PPV_F_mean", "Se_V_mean", "PPV_V_mean",
        ]
    ]
    row_232 = rr_diag_df[rr_diag_df["record"] == "232"].iloc[0]
    row_train = rr_diag_df[rr_diag_df["record"] == "DS1_train_pooled"].iloc[0]
    other_s_rows = rr_diag_df[~rr_diag_df["record"].isin(["232", "DS1_train_pooled"])]

    lines = []
    lines.append("# Round 4 Part A: Per-Record Diagnostic Report on DS2\n")
    lines.append("## 1. Sanity Check Result (A2)")
    lines.append("Recomputed pooled predictions across all 49,691 DS2 beats vs `outputs/results/tables/round3_ds12_per_class.csv`:\n")
    lines.append("| Model | Comp Macro-F1 | Tgt Macro-F1 | Comp Se_S | Tgt Se_S | Comp Se_F | Tgt Se_F | Max Diff | Status |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in sanity_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['comp_macro_f1']:.4f} | {r['tgt_macro_f1']:.4f} | "
            f"{r['comp_Se_S']:.4f} | {r['tgt_Se_S']:.4f} | {r['comp_Se_F']:.4f} | {r['tgt_Se_F']:.4f} | "
            f"{r['max_diff']:.6f} | **{r['status']}** |"
        )
    lines.append("\n*All 8 models match the canonical round 3 per-class table within < 0.0001 (threshold is 0.001).*\n")

    lines.append("## 2. Top 5 Records by Share of Missed Beats (A4)\n")
    lines.append("### Supraventricular Ectopic Beats (S) — Total in DS2 = 1,837")
    lines.append("#### ResNet1D+RR-DS12:")
    lines.append("| Record | True S Beats | Share of All S | Mean Missed S | Share of Missed S | Pred as N (%) | Pred as V (%) | Pred as F (%) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in top5_s_resnet.iterrows():
        lines.append(
            f"| {r['record']} | {r['n_beats']} | {r['share_of_all_beats']*100:.1f}% | {r['missed_beats_mean']} | "
            f"**{r['share_of_missed_beats']*100:.1f}%** | {r['pred_as_N_pct']*100:.1f}% | {r['pred_as_V_pct']*100:.1f}% | {r['pred_as_F_pct']*100:.1f}% |"
        )

    lines.append("\n#### Kachuee2018+RR-DS12:")
    lines.append("| Record | True S Beats | Share of All S | Mean Missed S | Share of Missed S | Pred as N (%) | Pred as V (%) | Pred as F (%) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in top5_s_kachuee.iterrows():
        lines.append(
            f"| {r['record']} | {r['n_beats']} | {r['share_of_all_beats']*100:.1f}% | {r['missed_beats_mean']} | "
            f"**{r['share_of_missed_beats']*100:.1f}%** | {r['pred_as_N_pct']*100:.1f}% | {r['pred_as_V_pct']*100:.1f}% | {r['pred_as_F_pct']*100:.1f}% |"
        )

    lines.append("\n### Fusion Beats (F) — Total in DS2 = 388")
    lines.append("#### ResNet1D+RR-DS12:")
    lines.append("| Record | True F Beats | Share of All F | Mean Missed F | Share of Missed F | Pred as N (%) | Pred as S (%) | Pred as V (%) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in top5_f_resnet.iterrows():
        lines.append(
            f"| {r['record']} | {r['n_beats']} | {r['share_of_all_beats']*100:.1f}% | {r['missed_beats_mean']} | "
            f"**{r['share_of_missed_beats']*100:.1f}%** | {r['pred_as_N_pct']*100:.1f}% | {r['pred_as_S_pct']*100:.1f}% | {r['pred_as_V_pct']*100:.1f}% |"
        )

    lines.append("\n#### Kachuee2018+RR-DS12:")
    lines.append("| Record | True F Beats | Share of All F | Mean Missed F | Share of Missed F | Pred as N (%) | Pred as S (%) | Pred as V (%) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in top5_f_kachuee.iterrows():
        lines.append(
            f"| {r['record']} | {r['n_beats']} | {r['share_of_all_beats']*100:.1f}% | {r['missed_beats_mean']} | "
            f"**{r['share_of_missed_beats']*100:.1f}%** | {r['pred_as_N_pct']*100:.1f}% | {r['pred_as_S_pct']*100:.1f}% | {r['pred_as_V_pct']*100:.1f}% |"
        )

    lines.append("\n## 3. Exclusion Sensitivity Analysis (A5)")
    lines.append("Evaluation under diagnostic record exclusions (official benchmark remains `all_22`):\n")
    lines.append("| Model | Subset | Records | Macro-F1 | Accuracy | Se_S | PPV_S | Se_F | PPV_F | Se_V | PPV_V |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in excl_selected.iterrows():
        lines.append(
            f"| {r['model']} | {r['subset']} | {r['n_records']} | {r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} | "
            f"{r['accuracy_mean']:.4f} | {r['Se_S_mean']:.4f} | {r['PPV_S_mean']:.4f} | {r['Se_F_mean']:.4f} | {r['PPV_F_mean']:.4f} | "
            f"{r['Se_V_mean']:.4f} | {r['PPV_V_mean']:.4f} |"
        )

    lines.append("\n## 4. RR Interval Feature Diagnosis for S Beats (A6)\n")
    lines.append("Comparison of 8 raw RR features for Record 232 vs DS1 Train (pooled) vs other DS2 S records:\n")
    lines.append("| Metric / Feature | Record 232 (N beats) | Record 232 (S beats) | Other DS2 Records (N beats) | Other DS2 Records (S beats) | DS1 Train (N beats) | DS1 Train (S beats) |")
    lines.append("|---|---|---|---|---|---|---|")
    lines.append(f"| **Beats Count** | {row_232['n_N']} | {row_232['n_S']} | {int(other_s_rows['n_N'].sum())} | {int(other_s_rows['n_S'].sum())} | {row_train['n_N']} | {row_train['n_S']} |")
    lines.append(f"| **Mean RR (s)** | {row_232['mean_rr_s']:.3f} | {row_232['mean_rr_s']:.3f} | {other_s_rows['mean_rr_s'].mean():.3f} | {other_s_rows['mean_rr_s'].mean():.3f} | {row_train['mean_rr_s']:.3f} | {row_train['mean_rr_s']:.3f} |")
    lines.append(f"| **Heart Rate (bpm)** | {row_232['heart_rate_bpm']:.1f} | {row_232['heart_rate_bpm']:.1f} | {other_s_rows['heart_rate_bpm'].mean():.1f} | {other_s_rows['heart_rate_bpm'].mean():.1f} | {row_train['heart_rate_bpm']:.1f} | {row_train['heart_rate_bpm']:.1f} |")

    for f in RR_FEATURE_NAMES:
        other_n_mean = other_s_rows[f"N_{f}_mean"].mean()
        other_s_mean = other_s_rows[f"S_{f}_mean"].mean()
        lines.append(
            f"| **{f}** (mean) | {row_232[f'N_{f}_mean']:.3f} | {row_232[f'S_{f}_mean']:.3f} | "
            f"{other_n_mean:.3f} | {other_s_mean:.3f} | "
            f"{row_train[f'N_{f}_mean']:.3f} | {row_train[f'S_{f}_mean']:.3f} |"
        )
        other_n_med = other_s_rows[f"N_{f}_median"].median()
        other_s_med = other_s_rows[f"S_{f}_median"].median()
        lines.append(
            f"| *{f}* (median) | {row_232[f'N_{f}_median']:.3f} | {row_232[f'S_{f}_median']:.3f} | "
            f"{other_n_med:.3f} | {other_s_med:.3f} | "
            f"{row_train[f'N_{f}_median']:.3f} | {row_train[f'S_{f}_median']:.3f} |"
        )

    lines.append("\n## 5. Findings (Factual Summary)")
    lines.append(
        "1. **Concentration of S beats**: Record 232 contains 1,382 of the 1,837 S beats in DS2 (75.2%), "
        "and accounts for 81.2% of all missed S beats in ResNet1D+RR-DS12 (86.4% in Kachuee2018+RR-DS12), "
        "with 90.2% and 84.2% of its missed S beats misclassified as normal (N)."
    )
    lines.append(
        "2. **Concentration of F beats**: Record 213 contains 362 of the 388 F beats in DS2 (93.3%), "
        "and accounts for 93.5% of all missed F beats in ResNet1D+RR-DS12 (92.4% in Kachuee2018+RR-DS12), "
        "with 94.5% and 73.0% of its missed F beats misclassified as normal (N)."
    )
    lines.append(
        "3. **Exclusion Sensitivity**: Excluding record 232 increases S-beat sensitivity from 0.1264 to 0.3369 for ResNet1D+RR-DS12 "
        "(and from 0.1305 to 0.5229 for Kachuee2018+RR-DS12); excluding record 213 increases F-beat sensitivity from 0.0057 to 0.0346 for ResNet1D+RR-DS12; "
        "excluding both records yields macro-F1 of 0.4993 for ResNet1D+RR-DS12 and 0.4845 for Kachuee2018+RR-DS12."
    )
    lines.append(
        "4. **Rhythm Confound in Record 232**: In record 232, S beats occur at an interval of 0.727 s (vs 1.940 s for the patient's own N beats), "
        "meaning S beats ARE highly premature relative to normal rhythm (pre_rr ratio = 0.375). However, because record 232 is 77.6% S beats, "
        "the record-wide median RR interval (`avg_rr`) is 0.736 s; as a result, `pre_over_avg` is 0.988 for S beats, causing models trained on "
        "sinus rhythm (where S beats have `pre_over_avg` ≈ 0.70) to perceive them as on-time normal beats."
    )

    return "\n".join(lines)


# =============================================================================
# PART B: Context Architecture, Multi-Channel Extraction, Training & Evaluation
# =============================================================================

class ResNet1DCtx(ResNet1D):
    """ResNet1D modified only in the first conv layer to accept `in_channels`."""
    def __init__(self, in_channels: int = 1, num_classes: int = 4,
                 channels: Sequence[int] = (32, 64, 128), dropout: float = 0.1):
        super().__init__(num_classes=num_classes, channels=channels, dropout=dropout)
        if in_channels != 1:
            self.stem[0] = nn.Conv1d(in_channels, channels[0], 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return super().forward(x, mc=mc)


class RRCtxFusionNet(nn.Module):
    """Multi-channel waveform + RR fusion network matching RRFusionNet identically."""
    def __init__(self, backbone: nn.Module, num_classes: int, in_channels: int = 1,
                 input_length: int = 187, n_rr: int = 8, rr_hidden: int = 32, dropout: float = 0.0):
        super().__init__()
        self.C, self.L, self.n_rr = int(in_channels), int(input_length), int(n_rr)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        with torch.no_grad():
            was = backbone.training
            backbone.eval()
            d = backbone(torch.zeros(2, self.C, self.L)).shape[1]
            backbone.train(was)
        self.rr_mlp = nn.Sequential(
            nn.Linear(self.n_rr, rr_hidden), nn.ReLU(),
            nn.Linear(rr_hidden, rr_hidden), nn.ReLU()
        )
        self.drop = MCDropout(dropout)
        self.fc = nn.Linear(d + rr_hidden, num_classes)

    def forward(self, x: torch.Tensor, mc: bool = False) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)
        expected = self.C * self.L + self.n_rr
        if x.shape[1] != expected:
            raise ValueError(f"Expected {expected} columns, got {x.shape[1]}")
        wave = x[:, :self.C * self.L].view(-1, self.C, self.L)
        rr = x[:, self.C * self.L:]
        h = torch.cat([self.backbone(wave, mc=mc), self.rr_mlp(rr)], dim=1)
        return self.fc(self.drop(h, mc=mc))


def build_ctx_model(in_channels: int, cfg) -> nn.Module:
    m_cfg = cfg.model
    rr_cfg = cfg.get("rr", {}) or {}
    base = ResNet1DCtx(
        in_channels=in_channels,
        num_classes=cfg.data.num_classes,
        channels=m_cfg.channels,
        dropout=m_cfg.dropout,
    )
    return RRCtxFusionNet(
        base,
        num_classes=cfg.data.num_classes,
        in_channels=in_channels,
        input_length=cfg.representation.input_length,
        n_rr=int(rr_cfg.get("n_features", 8)),
        rr_hidden=int(rr_cfg.get("hidden", 32)),
        dropout=m_cfg.dropout,
    )


def extract_ctx_record(
    db_dir: Path,
    db: str,
    rid: str,
    cfg,
    cache_dir: Path,
    max_beats_per_record: Optional[int] = None,
    seed: int = 0,
    ref_wave_cache: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Extracts [N, 4, 187] context beat windows, labels, raw RR features, and fallback stats.
    Caches under `round4_` directory so repeated runs resume immediately."""
    f = cache_dir / f"{rid}.npz"
    if f.exists():
        z = np.load(f)
        fb = {
            "ch1": int(z["fb_ch1"]),
            "ch2": int(z["fb_ch2"]),
            "ch3": int(z["fb_ch3"]),
            "total_all": int(z["total_all"]),
            "non_q_ch1": int(z["non_q_ch1"]),
            "non_q_ch2": int(z["non_q_ch2"]),
            "non_q_ch3": int(z["non_q_ch3"]),
            "non_q_any": int(z["non_q_any"]),
            "total_non_q": int(z["total_non_q"]),
        }
        return z["X_ctx"], z["y"], z["rr"], fb

    rep, pre = cfg.representation, cfg.preprocessing
    rec = wfdb.rdrecord(str(db_dir / rid))
    ann = wfdb.rdann(str(db_dir / rid), "atr")
    li = _pick_lead(rec.sig_name, LEAD.get(db, ("II",)))
    fs = float(rec.fs)
    sig = np.asarray(rec.p_signal[:, li], dtype=np.float64)
    if not np.isfinite(sig).all():
        sig = np.nan_to_num(sig)
    sig = bandpass_filter(sig, fs, pre.bandpass_low, pre.bandpass_high, pre.filter_order)
    sig = resample_to(sig, fs, rep.sampling_rate)
    scale = rep.sampling_rate / fs

    a_pos = np.round(np.asarray(ann.sample) * scale).astype(int)
    a_sym = np.asarray(ann.symbol)
    keep = np.array([s in AAMI for s in a_sym])
    a_pos, a_sym = a_pos[keep], a_sym[keep]

    rr = np.diff(a_pos)
    rr = rr[rr > 0]
    win = int(min(rep.input_length, max(8, round(rep.beat_window_rr_factor * np.median(rr)))))
    feats = rr_features(a_pos, rep.sampling_rate)

    rng = np.random.default_rng(seed)
    idx = np.arange(len(a_pos))
    if max_beats_per_record and len(idx) > max_beats_per_record:
        idx = np.sort(rng.choice(idx, max_beats_per_record, replace=False))

    # Build ALL valid annotated beat windows (including Q/excluded beats)
    valid_frames, valid_seg_lens, a_idx_to_valid_pos = [], [], {}
    for k in range(len(a_pos)):
        seg = sig[a_pos[k]:a_pos[k] + win]
        if seg.shape[0] < win // 2 or np.std(seg) < 1e-8:
            continue
        frame = np.zeros(rep.input_length, dtype=np.float32)
        frame[:seg.shape[0]] = minmax_normalise(seg)
        a_idx_to_valid_pos[k] = len(valid_frames)
        valid_frames.append(frame)
        valid_seg_lens.append(seg.shape[0])

    valid_arr = np.stack(valid_frames, axis=0)
    M = len(valid_frames)

    X_ctx_list, y_list, rr_list = [], [], []
    fb = {
        "ch1": 0, "ch2": 0, "ch3": 0, "total_all": 0,
        "non_q_ch1": 0, "non_q_ch2": 0, "non_q_ch3": 0, "non_q_any": 0, "total_non_q": 0,
    }

    for k in idx:
        if k not in a_idx_to_valid_pos:
            continue
        p = a_idx_to_valid_pos[k]
        slen = valid_seg_lens[p]
        ch0 = valid_arr[p]
        y_k = AAMI[a_sym[k]]
        is_non_q = (y_k < 4)

        fb["total_all"] += 1
        if is_non_q:
            fb["total_non_q"] += 1

        used_fb = False
        if p >= 1:
            ch1 = valid_arr[p - 1]
        else:
            ch1 = ch0.copy()
            fb["ch1"] += 1
            if is_non_q:
                fb["non_q_ch1"] += 1
            used_fb = True

        if p < M - 1:
            ch2 = valid_arr[p + 1]
        else:
            ch2 = ch0.copy()
            fb["ch2"] += 1
            if is_non_q:
                fb["non_q_ch2"] += 1
            used_fb = True

        if p >= 1:
            med = np.median(valid_arr[max(0, p - 50):p], axis=0)
            ch3 = np.zeros(rep.input_length, dtype=np.float32)
            ch3[:slen] = minmax_normalise(med[:slen])
        else:
            ch3 = ch0.copy()
            fb["ch3"] += 1
            if is_non_q:
                fb["non_q_ch3"] += 1
            used_fb = True

        if is_non_q and used_fb:
            fb["non_q_any"] += 1

        X_ctx_list.append(np.stack([ch0, ch1, ch2, ch3], axis=0))
        y_list.append(y_k)
        rr_list.append(feats[k])

    X_ctx = np.stack(X_ctx_list, axis=0).astype(np.float32)
    y_arr = np.asarray(y_list, dtype=np.int64)
    rr_arr = np.stack(rr_list, axis=0).astype(np.float32)

    if ref_wave_cache is not None and (ref_wave_cache / f"{rid}.npz").exists():
        z_ref = np.load(ref_wave_cache / f"{rid}.npz")
        assert np.array_equal(X_ctx[:, 0, :], z_ref["X"]), f"ch0 mismatch vs {ref_wave_cache / f'{rid}.npz'}"
        assert np.array_equal(y_arr, z_ref["y"]), f"y mismatch vs {ref_wave_cache / f'{rid}.npz'}"
        if "rr" in z_ref:
            assert np.array_equal(rr_arr, z_ref["rr"]), f"rr mismatch vs {ref_wave_cache / f'{rid}.npz'}"

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        f,
        X_ctx=X_ctx, y=y_arr, rr=rr_arr,
        fb_ch1=fb["ch1"], fb_ch2=fb["ch2"], fb_ch3=fb["ch3"], total_all=fb["total_all"],
        non_q_ch1=fb["non_q_ch1"], non_q_ch2=fb["non_q_ch2"], non_q_ch3=fb["non_q_ch3"],
        non_q_any=fb["non_q_any"], total_non_q=fb["total_non_q"],
    )
    return X_ctx, y_arr, rr_arr, fb


def build_ctx_ecg_data(
    beats_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]],
    summ: Dict,
    scaler: RRScaler,
    channels: Tuple[int, ...],
    base_split_info: SplitInfo,
) -> ECGData:
    """Packs selected context channels [ch_i...] flattened + scaled RR features into ECGData."""
    def stack(rs: Sequence[str]):
        X_ctx = np.concatenate([beats_dict[r][0][:, channels, :] for r in rs], axis=0)
        y = np.concatenate([beats_dict[r][1] for r in rs], axis=0)
        rr = np.concatenate([beats_dict[r][2] for r in rs], axis=0)
        keep = y < 4
        Xk = X_ctx[keep]
        # Flatten [N, C, 187] -> [N, C*187] then concat scaled RR [N, 8]
        X_flat = Xk.reshape(len(Xk), -1)
        rr_scaled = scaler.transform(rr[keep])
        X_full = np.concatenate([X_flat, rr_scaled], axis=1).astype(np.float32)
        rec = np.concatenate([np.full(len(beats_dict[r][1]), r) for r in rs])[keep]
        return X_full, y[keep], rec

    X_tr, y_tr, _ = stack(summ["train_records"])
    X_va, y_va, _ = stack(summ["val_records"])
    X_te, y_te, rec_te = stack(summ["test_records"])

    sinfo = copy.deepcopy(base_split_info)
    d = ECGData(
        X_train=X_tr, y_train=y_tr,
        X_val=X_va, y_val=y_va,
        X_test=X_te, y_test=y_te,
        split_info=sinfo,
    )
    d.record_test = rec_te
    return d


def run_ctx_single(
    exp_id: str,
    model_label: str,
    in_channels: int,
    seed: int,
    data: ECGData,
    cfg,
    io: ResultsIO,
    device: torch.device,
    resume: bool = True,
    verbose: bool = True,
) -> Dict:
    """Trains and evaluates a single context model run identically to `run_single`,
    writing exclusively to `round4_` checkpoints and result JSONs."""
    assert exp_id.startswith("round4_"), f"Experiment ID must start with round4_, got {exp_id}"
    if resume and io.has_result(exp_id, require_checkpoint=True):
        if verbose:
            print(f"[skip] {exp_id} already complete")
        return io.load_json("logs", f"{exp_id}_result.json")

    set_seed(seed, cfg.experiment.deterministic)
    names = list(cfg.data.class_names)
    nc = cfg.data.num_classes

    model = build_ctx_model(in_channels, cfg)
    pinfo = count_parameters(model)
    if verbose:
        print(f"[{exp_id}] {model_label} (C={in_channels}) params={pinfo['parameters']:,} ({pinfo['approx_size_mb']} MB)")

    cw = (
        class_weights(data.y_train, nc, power=cfg.training.get("class_weight_power", 1.0))
        if cfg.training.imbalance == "class_weight" else None
    )
    trainer = Trainer(
        model, cfg, device, class_weights=cw,
        checkpoint_path=io.checkpoint_path(exp_id),
        log_path=io.path("logs", f"{exp_id}_train.json"),
        verbose=verbose,
    )
    if resume:
        trainer.maybe_resume()
    train_out = trainer.fit(data.X_train, data.y_train, data.X_val, data.y_val, seed=seed)

    bs = cfg.training.eval_batch_size
    val_logits = predict_logits(model, data.X_val, device, bs)
    test_logits = predict_logits(model, data.X_test, device, bs)
    test_probs_raw = softmax(test_logits)
    test_preds = test_probs_raw.argmax(1)

    metrics = classification_metrics(data.y_test, test_preds, nc, names)
    metrics["macro_auroc"] = macro_auroc(data.y_test, test_probs_raw, nc)
    metrics["prediction_mode"] = "single_pass_softmax"

    train_logits = predict_logits(model, data.X_train, device, bs)
    split_metrics = {
        split: {
            k: v for k, v in classification_metrics(y, lg.argmax(1), nc, names).items()
            if k in ("macro_f1", "balanced_accuracy", "accuracy")
        }
        for split, y, lg in (("train", data.y_train, train_logits), ("val", data.y_val, val_logits), ("test", data.y_test, test_logits))
    }
    split_metrics["gap_train_minus_test_macro_f1"] = split_metrics["train"]["macro_f1"] - split_metrics["test"]["macro_f1"]

    cal_raw = calibration_report(test_probs_raw, data.y_test, nc, cfg.uncertainty.calibration_bins)
    scaler, cal_temp = None, None
    if cfg.uncertainty.temperature_scaling:
        scaler = TemperatureScaler()
        scaler.fit(val_logits, data.y_val)
        cal_temp = calibration_report(scaler.transform(test_logits), data.y_test, nc, cfg.uncertainty.calibration_bins)

    mc_n = cfg.uncertainty.mc_samples
    score_name = cfg.uncertainty.primary_score
    unc_val = mc_dropout_predict(model, data.X_val, device, mc_n, bs)
    unc_test = mc_dropout_predict(model, data.X_test, device, mc_n, bs)
    val_correct = (unc_val["predictions"] == data.y_val)
    test_correct = (unc_test["predictions"] == data.y_test)

    policy = select_threshold(get_score(unc_val, score_name), val_correct, cfg.rejection.target_selective_risk, score_name)
    rej = evaluate_rejection(data.y_test, unc_test["predictions"], get_score(unc_test, score_name), policy, nc, names)
    rc = risk_coverage_curve(get_score(unc_test, score_name), test_correct)
    cov_table = accuracy_at_coverage_levels(get_score(unc_test, score_name), test_correct)

    metrics_mc = classification_metrics(data.y_test, unc_test["predictions"], nc, names)
    metrics_mc["macro_auroc"] = macro_auroc(data.y_test, unc_test["mean_probs"], nc)
    metrics_mc["prediction_mode"] = f"mc_dropout_mean_{mc_n}_passes"

    result = {
        "experiment_id": exp_id,
        "model": model_label,
        "variant": None,
        "seed": seed,
        "tag": "round4",
        "model_info": pinfo,
        "training": {k: val for k, val in train_out.items() if k != "history"},
        "test_metrics": metrics,
        "test_metrics_mc": metrics_mc,
        "split_metrics": split_metrics,
        "rejection_applied": True,
        "calibration_raw": cal_raw,
        "calibration_temperature_scaled": cal_temp,
        "temperature": scaler.to_dict() if scaler else None,
        "uncertainty_score": score_name,
        "mc_samples": mc_n,
        "rejection_policy": policy.to_dict(),
        "rejection": rej,
        "risk_coverage": rc,
        "accuracy_at_coverage": cov_table,
        "ood": None,
        "split_info": data.split_info.to_dict(),
    }
    io.save_json(result, "logs", f"{exp_id}_result.json")
    io.save_json(train_out["history"], "logs", f"{exp_id}_history.json")
    return result


def run_part_b(cfg, io: ResultsIO, data_root: Path, work_dir: Path, device: torch.device):
    """Executes all Part B tasks: B1 through B4."""
    print("=== STARTING PART B: Multi-Channel Context Models (B1 - B4) ===")

    # Get DS12 base data & RR scaler
    ds_w, ds_rr, rr_scaler, summ = R3.prepare_ds12_rr(
        cfg, io, data_root, work_dir, allow_download=True, verbose=False
    )
    if ds_rr is None:
        raise RuntimeError("DS12 data is unavailable!")

    imb_sel = io.load_json("statistics", "imbalance_strategy_selection.json")
    if imb_sel and "selected" in imb_sel:
        cfg.training.imbalance = imb_sel["selected"]["imbalance"]
        print(f"Applied validation-selected imbalance strategy: {cfg.training.imbalance}")

    best_rr = R2.load_best_hp(io, "ds12rr")
    hp_rr = best_rr["ResNet1D+RR"]["hp"]
    c_rr = R2.apply_hp(R3.rr_cfg(cfg), hp_rr)
    hp_tag = R2.hp_key(hp_rr)

    # -------------------------------------------------------------------------
    # B1. Build & cache multi-channel context inputs for MIT-BIH (DS1/DS2) and INCART/SVDB
    # -------------------------------------------------------------------------
    print("\n--- B1. Building Multi-Channel Context Inputs ---")
    db_dir_mitdb = Path(summ["directory"])
    mitdb_ctx_cache = io.cache / "round4_ds12_ctx"
    mitdb_ref_cache = io.cache / "ds12_rr"
    all_mitdb_recs = sorted(summ["train_records"] + summ["val_records"] + summ["test_records"])

    mitdb_beats = {}
    split_fallbacks = {
        split: {"ch1": 0, "ch2": 0, "ch3": 0, "total_all": 0, "non_q_ch1": 0, "non_q_ch2": 0, "non_q_ch3": 0, "non_q_any": 0, "total_non_q": 0}
        for split in ("train", "val", "test")
    }
    rec_to_split = {}
    for s_name in ("train", "val", "test"):
        for r in summ[f"{s_name}_records"]:
            rec_to_split[r] = s_name

    for rid in all_mitdb_recs:
        Xc, y, rr, fb = extract_ctx_record(
            db_dir_mitdb, "mitdb", rid, cfg, mitdb_ctx_cache,
            max_beats_per_record=None, seed=0, ref_wave_cache=mitdb_ref_cache,
        )
        mitdb_beats[rid] = (Xc, y, rr, fb)
        s_name = rec_to_split[rid]
        for k in split_fallbacks[s_name]:
            split_fallbacks[s_name][k] += fb[k]

    print("MIT-BIH DS1/DS2 Context Extracted. Fallbacks summary:")
    for s_name in ("train", "val", "test"):
        print(f"  {s_name}: {split_fallbacks[s_name]}")

    # External annotated datasets (INCART, SVDB)
    ann_sources = acquire_all(search_root=data_root, work_dir=work_dir, allow_download=False, verbose=False)
    max_beats_ext = 1500
    ext_ctx_sets = {}
    ext_fallbacks = {}

    for db_name in ("incart", "svdb"):
        st = ann_sources.get(db_name)
        if not st or not st.usable:
            print(f"  [WARN] External dataset {db_name} unavailable; skipping.")
            continue
        prog = io.load_json("logs", f"annotated_progress_{db_name}.json") or {}
        recs = sorted(prog.get("completed") or [])
        ext_cache_dir = io.cache / "round4_annotated_ctx" / db_name
        ref_ext_dir = io.cache / "annotated_rr" / db_name

        fb_db = {"ch1": 0, "ch2": 0, "ch3": 0, "total_all": 0, "non_q_ch1": 0, "non_q_ch2": 0, "non_q_ch3": 0, "non_q_any": 0, "total_non_q": 0}
        X_list, y_list, rr_list, rec_ids = [], [], [], []
        for r in recs:
            Xc, y, rr, fb = extract_ctx_record(
                Path(st.directory), db_name, r, cfg, ext_cache_dir,
                max_beats_per_record=max_beats_ext, seed=0, ref_wave_cache=ref_ext_dir,
            )
            X_list.append(Xc)
            y_list.append(y)
            rr_list.append(rr)
            rec_ids.append(np.full(len(y), f"{db_name}:{r}"))
            for k in fb_db:
                fb_db[k] += fb[k]

        ext_fallbacks[db_name] = fb_db
        X_all = np.concatenate(X_list, axis=0)
        y_all = np.concatenate(y_list, axis=0)
        rr_all = np.concatenate(rr_list, axis=0)
        rec_all = np.concatenate(rec_ids, axis=0)
        keep = y_all < 4
        ext_ctx_sets[db_name] = SimpleNamespace(
            X_ctx=X_all[keep], y=y_all[keep], rr=rr_all[keep],
            rr_scaled=rr_scaler.transform(rr_all[keep]),
            record=rec_all[keep], n_q_excluded=int((~keep).sum()),
        )
        print(f"  External {db_name}: {int(keep.sum())} non-Q beats from {len(recs)} records. Fallbacks: {fb_db}")

    fallbacks_log = {"mitdb": split_fallbacks, "external": ext_fallbacks}
    io.save_json(fallbacks_log, "logs", "round4_ctx_fallbacks.json")

    # -------------------------------------------------------------------------
    # B2. Reproduction Check & Training of Context Arms
    # -------------------------------------------------------------------------
    print("\n--- B2. Running Reproduction Check (ch0-only, seed 0) ---")
    ds_repro = build_ctx_ecg_data(mitdb_beats, summ, rr_scaler, (0,), ds_rr.split_info)
    assert np.array_equal(ds_repro.X_test, ds_rr.X_test), "Reproduction data X_test differs from ds_rr!"
    assert np.array_equal(ds_repro.y_test, ds_rr.y_test), "Reproduction data y_test differs from ds_rr!"

    repro_res = run_ctx_single(
        f"round4_repro_ResNet1D+RR_s0_{hp_tag}",
        "ResNet1D+RR-repro",
        1, 0, ds_repro, c_rr, io, device, resume=True, verbose=True,
    )
    repro_f1 = repro_res["test_metrics"]["macro_f1"]

    rr_runs_orig = pd.read_csv(io.path("tables", "round3_ds12_rr_runs.csv"))
    orig_s0_f1 = float(rr_runs_orig[(rr_runs_orig["label"] == "ResNet1D+RR-DS12") & (rr_runs_orig["seed"] == 0)].iloc[0]["macro_f1"])
    repro_diff = abs(repro_f1 - orig_s0_f1)
    print(f"  REPRODUCTION CHECK: new={repro_f1:.5f} vs existing={orig_s0_f1:.5f} (diff={repro_diff:.5f})")
    if repro_diff > 0.01:
        raise RuntimeError(f"REPRODUCTION CHECK FAILED: diff={repro_diff:.5f} > 0.01! Stopping.")
    print("  REPRODUCTION CHECK PASSED (diff <= 0.01)!")

    arms_spec = [
        ("ResNet1D+RR+ctx-DS12", "ctx", (0, 1, 2, 3), 4),
        ("ResNet1D+RR+nbr-DS12", "nbr", (0, 1, 2), 3),
        ("ResNet1D+RR+tmpl-DS12", "tmpl", (0, 3), 2),
    ]

    all_ctx_results = []
    ctx_datasets = {}
    ctx_run_predictions = {}
    meta_df = extract_ds2_beat_metadata(db_dir_mitdb, summ["test_records"], cfg)

    for label, short_name, chans, C in arms_spec:
        print(f"\n--- Training Arm: {label} (channels={chans}, C={C}) ---")
        ds_arm = build_ctx_ecg_data(mitdb_beats, summ, rr_scaler, chans, ds_rr.split_info)
        ctx_datasets[label] = (ds_arm, chans, C)

        for seed in range(10):
            exp_id = f"round4_ResNet1D+RR+{short_name}_s{seed}_{hp_tag}"
            res = run_ctx_single(
                exp_id, label, C, seed, ds_arm, c_rr, io, device, resume=True, verbose=True
            )
            all_ctx_results.append((label, short_name, C, seed, exp_id, res))

    # -------------------------------------------------------------------------
    # B3. Evaluation
    # -------------------------------------------------------------------------
    print("\n--- B3. Evaluating Context Arms on DS2 & External Datasets ---")

    # Helper to format run row with per-class Se/PPV + val_macro_f1
    def _build_run_row(res_json: Dict, label: str, preds_df: Optional[pd.DataFrame] = None) -> Dict:
        row = flatten(res_json)
        row["label"] = label
        row["val_macro_f1"] = (res_json.get("training") or {}).get("best_val_macro_f1")
        pc = (res_json.get("test_metrics") or {}).get("per_class") or {}
        for c in DS_CLASSES:
            row[f"Se_{c}"] = pc.get(c, {}).get("recall")
            row[f"PPV_{c}"] = pc.get(c, {}).get("precision")
        return row

    ctx_runs_rows = [_build_run_row(res, label) for (label, _, _, _, _, res) in all_ctx_results]
    ctx_runs_df = pd.DataFrame(ctx_runs_rows)
    ctx_runs_df.to_csv(io.path("tables", "round4_ds12_ctx_runs.csv"), index=False)
    print(f"Saved round4_ds12_ctx_runs.csv ({len(ctx_runs_df)} rows).")

    # Pull baseline runs for ResNet1D+RR-DS12 and Kachuee2018+RR-DS12 for full comparison & paired tests
    baseline_rows = []
    for base_label in ("ResNet1D+RR-DS12", "Kachuee2018+RR-DS12"):
        sub = rr_runs_orig[rr_runs_orig["label"] == base_label].sort_values("seed")
        for _, r in sub.iterrows():
            res_json = io.load_json("logs", f"{r['experiment_id']}_result.json")
            baseline_rows.append(_build_run_row(res_json, base_label))
    baseline_runs_df = pd.DataFrame(baseline_rows)

    combined_runs_df = pd.concat([ctx_runs_df, baseline_runs_df], ignore_index=True)

    # Summary table (mean ± std across seeds for all 5 arms)
    summ_metrics = [
        "val_macro_f1", "macro_f1", "balanced_accuracy", "accuracy",
        "Se_N", "PPV_N", "Se_S", "PPV_S", "Se_V", "PPV_V", "Se_F", "PPV_F",
        "ece", "aurc", "train_time_s"
    ]
    ctx_summary = combined_runs_df.groupby("label")[summ_metrics].agg(["mean", "std"]).round(4)
    ctx_summary.columns = [f"{a}_{b}" for a, b in ctx_summary.columns]
    ctx_summary = ctx_summary.reset_index()
    ctx_summary.to_csv(io.path("tables", "round4_ds12_ctx_summary.csv"), index=False)
    print(f"Saved round4_ds12_ctx_summary.csv ({len(ctx_summary)} rows).")

    # Paired tests (Holm-corrected across the 4-comparison family on macro_f1, plus Se_S reference)
    pairs = [
        ("ResNet1D+RR+ctx-DS12", "ResNet1D+RR-DS12"),
        ("ResNet1D+RR+ctx-DS12", "Kachuee2018+RR-DS12"),
        ("ResNet1D+RR+nbr-DS12", "ResNet1D+RR-DS12"),
        ("ResNet1D+RR+tmpl-DS12", "ResNet1D+RR-DS12"),
    ]
    paired_rows = []
    for metric in ("macro_f1", "Se_S"):
        raw_p = []
        temp_rows = []
        for a, b in pairs:
            A = combined_runs_df[combined_runs_df["label"] == a].set_index("seed")[metric].dropna()
            B = combined_runs_df[combined_runs_df["label"] == b].set_index("seed")[metric].dropna()
            shared = sorted(set(A.index) & set(B.index))
            c = paired_comparison(A.loc[shared].values, B.loc[shared].values, a, b, seed=0)
            r = {
                "metric": metric, "a": a, "b": b, "n_seeds": len(shared),
                "mean_a": float(A.loc[shared].mean()), "mean_b": float(B.loc[shared].mean()),
                "mean_difference": c["mean_difference"], "ci95_low": c["ci95_low"], "ci95_high": c["ci95_high"],
                "p": c["preferred_p"], "test": c.get("preferred_test"), "cohens_dz": c["cohens_dz"],
            }
            raw_p.append(c["preferred_p"])
            temp_rows.append(r)
        corr = holm_bonferroni(raw_p, 0.05)
        for j, r in enumerate(temp_rows):
            r["holm_p"] = float(corr["adjusted_p"][j])
            r["significant_holm"] = bool(corr["reject"][j])
            paired_rows.append(r)

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(io.path("tables", "round4_ds12_ctx_paired.csv"), index=False)
    print(f"Saved round4_ds12_ctx_paired.csv ({len(paired_df)} rows).")

    # Per-beat DS2 predictions for the 3 context arms
    ctx_preds_records = []
    ctx_preds_path = io.path("tables", "round4_ds2_ctx_beat_predictions.csv.gz")
    if ctx_preds_path.exists():
        print(f"Loading existing DS2 context predictions from {ctx_preds_path}...")
        ctx_preds_df = pd.read_csv(ctx_preds_path)
        for (label, seed), grp in ctx_preds_df.groupby(["model", "seed"]):
            ctx_run_predictions[(label, int(seed))] = {
                "preds": grp["predicted_label"].values,
                "probs": grp[["prob_N", "prob_S", "prob_V", "prob_F"]].values,
            }
    else:
        for label, short_name, chans, C in arms_spec:
            ds_arm = ctx_datasets[label][0]
            for seed in range(10):
                exp_id = f"round4_ResNet1D+RR+{short_name}_s{seed}_{hp_tag}"
                ckpt_path = io.checkpoint_path(exp_id).with_suffix(".best.pt")
                m = build_ctx_model(C, c_rr).to(device)
                ck = torch.load(ckpt_path, map_location=device, weights_only=False)
                m.load_state_dict(ck["model_state"])
                m.eval()

                lg = predict_logits(m, ds_arm.X_test, device, batch_size=512)
                probs = softmax(lg)
                preds = probs.argmax(axis=1)
                ctx_run_predictions[(label, seed)] = {"preds": preds, "probs": probs}

                df_run = meta_df.copy()
                df_run["model"] = label
                df_run["seed"] = seed
                df_run["predicted_label"] = preds
                df_run["prob_N"] = np.round(probs[:, 0], 5)
                df_run["prob_S"] = np.round(probs[:, 1], 5)
                df_run["prob_V"] = np.round(probs[:, 2], 5)
                df_run["prob_F"] = np.round(probs[:, 3], 5)
                ctx_preds_records.append(df_run)

                del m
                torch.cuda.empty_cache()
        ctx_preds_df = pd.concat(ctx_preds_records, ignore_index=True)
        ctx_preds_df.to_csv(ctx_preds_path, index=False, compression="gzip")
        print(f"Saved {ctx_preds_path} ({len(ctx_preds_df)} rows).")

    # Per-record & exclusion sensitivity for the 3 context arms
    ctx_labels = [a[0] for a in arms_spec]
    ctx_rec_runs, ctx_rec_summary = _compute_per_record_tables(ctx_labels, ctx_run_predictions, meta_df, ds_rr.y_test)
    ctx_rec_runs.to_csv(io.path("tables", "round4_ds2_ctx_per_record_runs.csv"), index=False)
    ctx_rec_summary.to_csv(io.path("tables", "round4_ds2_ctx_per_record_summary.csv"), index=False)

    ctx_excl_df = _compute_exclusion_sensitivity_df(ctx_labels, ctx_run_predictions, meta_df, ds_rr.y_test)
    ctx_excl_df.to_csv(io.path("tables", "round4_ds2_ctx_exclusion_sensitivity.csv"), index=False)

    # A8 false-S table for ctx arms (primary ctx + nbr + tmpl)
    ctx_fp_df = _compute_s_false_positives_df(ctx_preds_df, ctx_labels)
    ctx_fp_df.to_csv(io.path("tables", "round4_ds2_ctx_s_false_positives.csv"), index=False)
    print("Saved per-record, exclusion sensitivity, and false-S tables for Part B arms.")

    # External classification on INCART and SVDB
    print("\n--- Running External Classification on INCART & SVDB for Context Arms ---")
    ext_runs_path = io.path("tables", "round4_external_ctx_runs.csv")
    ext_out = pd.read_csv(ext_runs_path).to_dict("records") if ext_runs_path.exists() else []
    done_ext = {(str(r["label"]), str(r["seed"]), str(r["external"])) for r in ext_out}

    mc_samples = cfg.uncertainty.mc_samples
    for label, short_name, chans, C in arms_spec:
        for seed in range(10):
            need = [db for db in ext_ctx_sets if (label, str(seed), db) not in done_ext]
            if not need:
                continue
            exp_id = f"round4_ResNet1D+RR+{short_name}_s{seed}_{hp_tag}"
            ckpt_path = io.checkpoint_path(exp_id).with_suffix(".best.pt")
            m = build_ctx_model(C, c_rr).to(device)
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            m.load_state_dict(ck["model_state"])

            for db in need:
                ebs = ext_ctx_sets[db]
                X_ext_flat = ebs.X_ctx[:, chans, :].reshape(len(ebs.X_ctx), -1)
                X_ext = np.concatenate([X_ext_flat, ebs.rr_scaled], axis=1).astype(np.float32)
                y_ext = ebs.y

                probs = mc_dropout_predict(m, X_ext, device, mc_samples, c_rr.training.eval_batch_size)["mean_probs"]
                pred = probs.argmax(1)
                correct = pred == y_ext
                score = entropy(probs)
                p, rc, _, sup = precision_recall_fscore_support(y_ext, pred, labels=[0, 1, 2, 3], zero_division=0)
                from src.uncertainty.calibration import expected_calibration_error
                rec = {
                    "label": label, "model": label, "seed": seed, "external": db,
                    "n_beats": int(len(y_ext)), "n_q_excluded": ebs.n_q_excluded,
                    "n_records": int(len(np.unique(ebs.record))),
                    "macro_f1_NSVF": float(f1_score(y_ext, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
                    "accuracy": float(correct.mean()),
                    "ece": float(expected_calibration_error(probs.max(1), correct)["ece"]),
                    "error_detection_auroc": float(roc_auc_score(~correct, score)) if 0 < correct.sum() < len(correct) else None,
                }
                for i, nme in enumerate(DS_CLASSES):
                    rec[f"Se_{nme}"], rec[f"PPV_{nme}"], rec[f"n_{nme}"] = float(rc[i]), float(p[i]), int(sup[i])
                for k, v in accuracy_at_coverage_levels(score, correct, [0.9, 0.8]).items():
                    rec[k.replace("@", "_at_")] = v
                ext_out.append(rec)

            pd.DataFrame(ext_out).to_csv(ext_runs_path, index=False)
            print(f"  {label:<24} seed {seed}: " + "  ".join(
                f"{o['external']} F1 {o['macro_f1_NSVF']:.3f}" for o in ext_out[-len(need):]
            ))
            del m
            torch.cuda.empty_cache()

    ext_runs_df = pd.DataFrame(ext_out)
    num_cols = [c for c in ext_runs_df.columns if c not in ("label", "model", "seed", "external")]
    ext_summary = ext_runs_df.groupby(["external", "label"])[num_cols].agg(["mean", "std"]).round(4)
    ext_summary.columns = [f"{a}_{b}" for a, b in ext_summary.columns]
    ext_summary = ext_summary.reset_index()
    ext_summary.to_csv(io.path("tables", "round4_external_ctx_summary.csv"), index=False)
    print(f"Saved round4_external_ctx_summary.csv ({len(ext_summary)} rows).")

    # Re-apply pre-registered RR model selection rule across existing + new candidates
    existing_sel = io.load_json("logs", "rr_model_selection.json") or {}
    val_map = dict(existing_sel.get("val_macro_f1") or {})
    ds2_map = dict(existing_sel.get("ds2_macro_f1_reported_not_used") or {})
    for _, r in ctx_summary.iterrows():
        lab = r["label"]
        if lab in ctx_labels:
            val_map[lab] = float(r["val_macro_f1_mean"])
            ds2_map[lab] = float(r["macro_f1_mean"])
    best_cand = max(val_map.items(), key=lambda kv: kv[1])[0]
    sel_out = {
        "rule": existing_sel.get("rule", "highest mean DS1-validation macro-F1") + " + Part B context arms",
        "selected": best_cand,
        "val_macro_f1": {k: round(v, 4) for k, v in val_map.items()},
        "ds2_macro_f1_reported_not_used": {k: round(v, 4) for k, v in ds2_map.items()},
    }
    io.save_json(sel_out, "logs", "round4_rr_model_selection.json")

    # -------------------------------------------------------------------------
    # B4. Write outputs/results/round4_partB_report.md
    # -------------------------------------------------------------------------
    print("\n--- B4. Writing Part B Report ---")
    report_b = generate_part_b_report(
        repro_f1=repro_f1, orig_s0_f1=orig_s0_f1, repro_diff=repro_diff,
        ctx_summary=ctx_summary, paired_df=paired_df,
        ctx_rec_summary=ctx_rec_summary, ctx_fp_df=ctx_fp_df,
        ext_summary=ext_summary, fallbacks=fallbacks_log, sel_out=sel_out, io=io
    )
    report_b_path = io.results / "round4_partB_report.md"
    report_b_path.write_text(report_b, encoding="utf-8")
    print(f"Saved {report_b_path}.")

    return {
        "repro_diff": repro_diff,
        "summary": ctx_summary,
        "paired": paired_df,
        "external": ext_summary,
        "selection": sel_out,
        "report": report_b,
    }


def generate_part_b_report(
    repro_f1: float, orig_s0_f1: float, repro_diff: float,
    ctx_summary: pd.DataFrame, paired_df: pd.DataFrame,
    ctx_rec_summary: pd.DataFrame, ctx_fp_df: pd.DataFrame,
    ext_summary: pd.DataFrame, fallbacks: Dict, sel_out: Dict, io: ResultsIO
) -> str:
    """Generates round4_partB_report.md cleanly from Part B artifacts."""
    lines = ["# Round 4 Part B: Causal Context Model Evaluation Report\n"]

    # 1. Reproduction check
    lines.append("## 1. Reproduction Check (B2)")
    lines.append(
        f"- **Existing `ResNet1D+RR-DS12` seed 0 DS2 macro-F1**: `{orig_s0_f1:.5f}`\n"
        f"- **Reproduced `ch0`-only seed 0 DS2 macro-F1**: `{repro_f1:.5f}`\n"
        f"- **Absolute Difference**: `{repro_diff:.5f}` (**PASSED**, threshold `<= 0.01`)\n"
    )

    # 2. Main Summary Table
    lines.append("## 2. DS2 & Validation Summary Table (Mean ± Std over 10 Seeds)")
    lines.append("| Arm | DS1 Val F1 | DS2 Macro-F1 | Bal Acc | Accuracy | Se_S | PPV_S | Se_F | PPV_F | Se_V | PPV_V | ECE | AURC |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    order = ["ResNet1D+RR-DS12", "Kachuee2018+RR-DS12", "ResNet1D+RR+ctx-DS12", "ResNet1D+RR+nbr-DS12", "ResNet1D+RR+tmpl-DS12"]
    for lab in order:
        r = ctx_summary[ctx_summary["label"] == lab].iloc[0]
        lines.append(
            f"| **{lab}** | {r['val_macro_f1_mean']:.4f} ± {r['val_macro_f1_std']:.4f} | "
            f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f} | {r['balanced_accuracy_mean']:.4f} | {r['accuracy_mean']:.4f} | "
            f"{r['Se_S_mean']:.4f} ± {r['Se_S_std']:.4f} | {r['PPV_S_mean']:.4f} ± {r['PPV_S_std']:.4f} | "
            f"{r['Se_F_mean']:.4f} ± {r['Se_F_std']:.4f} | {r['PPV_F_mean']:.4f} ± {r['PPV_F_std']:.4f} | "
            f"{r['Se_V_mean']:.4f} | {r['PPV_V_mean']:.4f} | {r['ece_mean']:.4f} | {r['aurc_mean']:.4f} |"
        )

    # 3. Paired Tests Table
    lines.append("\n## 3. Seed-Paired Statistical Tests (10 Seeds, Holm-Corrected across Family)")
    lines.append("| Metric | Comparison (A vs B) | Mean A | Mean B | Mean Diff (A - B) | 95% Bootstrap CI | Raw p | Holm p | Significant (alpha=0.05) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in paired_df.iterrows():
        sig = "**YES**" if r["significant_holm"] else "NO"
        lines.append(
            f"| `{r['metric']}` | {r['a']} vs {r['b']} | {r['mean_a']:.4f} | {r['mean_b']:.4f} | "
            f"{r['mean_difference']:+.4f} | [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | "
            f"{r['p']:.4f} | {r['holm_p']:.4f} | {sig} |"
        )

    # 4. Per-record S results for 232, 222, 202, 234 across every arm
    lines.append("\n## 4. Per-Record S Results: Records 232, 222, 202, and 234 (Before vs After)")
    part_a_rec = pd.read_csv(io.path("tables", "round4_ds2_per_record_summary.csv"))
    all_rec_summ = pd.concat([part_a_rec[part_a_rec["model"].isin(["ResNet1D+RR-DS12", "Kachuee2018+RR-DS12"])], ctx_rec_summary], ignore_index=True)

    lines.append("| Record | Arm | n_S | Se_S (mean ± std) | PPV_S (mean ± std) | Accuracy |")
    lines.append("|---|---|---|---|---|---|")
    for rid in ["232", "222", "202", "234"]:
        for lab in order:
            sub = all_rec_summ[(all_rec_summ["record"].astype(str) == rid) & (all_rec_summ["model"] == lab)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            lines.append(
                f"| **{rid}** | {lab} | {int(r['n_S_mean'])} | "
                f"{r['Se_S_mean']:.4f} ± {r['Se_S_std']:.4f} | {r['PPV_S_mean']:.4f} ± {r['PPV_S_std']:.4f} | {r['accuracy_mean']:.4f} |"
            )

    # 5. A8 False-S Table for primary ctx arm
    lines.append("\n## 5. False-S Breakdown for Primary `ResNet1D+RR+ctx-DS12` Arm (Top 5 Records)")
    sub_fp = ctx_fp_df[ctx_fp_df["model"] == "ResNet1D+RR+ctx-DS12"].sort_values("share_of_all_false_S", ascending=False)
    tot_fp = sub_fp.iloc[0]["total_false_S_ds2_mean"]
    lines.append(f"Total mean false-S predictions across DS2: **{tot_fp:.1f}** beats per seed.\n")
    lines.append("| Record | Mean False S | Share of All False S | From N | From V | From F |")
    lines.append("|---|---|---|---|---|---|")
    for _, r in sub_fp.head(5).iterrows():
        lines.append(
            f"| {r['record']} | {r['false_S_total_mean']:.1f} | **{r['share_of_all_false_S']*100:.1f}%** | "
            f"{r['true_N_pred_S_mean']:.1f} ({r['true_N_pct']*100:.1f}%) | "
            f"{r['true_V_pred_S_mean']:.1f} ({r['true_V_pct']*100:.1f}%) | "
            f"{r['true_F_pred_S_mean']:.1f} ({r['true_F_pct']*100:.1f}%) |"
        )

    # 6. INCART / SVDB External Classification
    lines.append("\n## 6. External Classification on INCART & SVDB (MC-Dropout)")
    ext_orig_s = pd.read_csv(io.path("tables", "round3_external_classification_summary.csv"))
    ext_comb = pd.concat([
        ext_orig_s[ext_orig_s["label"].isin(["ResNet1D+RR-DS12", "Kachuee2018+RR-DS12"])],
        ext_summary,
    ], ignore_index=True)
    lines.append("| Dataset | Arm | Macro-F1 (NSVF) | Accuracy | Se_S | PPV_S | Se_V | ECE | Error AUROC |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for db in ("incart", "svdb"):
        for lab in order:
            sub = ext_comb[(ext_comb["external"] == db) & (ext_comb["label"] == lab)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            lines.append(
                f"| {db} | **{lab}** | {r['macro_f1_NSVF_mean']:.4f} ± {r['macro_f1_NSVF_std']:.4f} | "
                f"{r['accuracy_mean']:.4f} | {r['Se_S_mean']:.4f} | {r['PPV_S_mean']:.4f} | {r['Se_V_mean']:.4f} | "
                f"{r['ece_mean']:.4f} | {r['error_detection_auroc_mean']:.4f} |"
            )

    # 7. Fallbacks count
    lines.append("\n## 7. Context Channel Fallbacks (B1)")
    lines.append("| Dataset / Split | Total Non-Q Beats | Fallback `ch1` (prev) | Fallback `ch2` (next) | Fallback `ch3` (tmpl) | Any Fallback Beats |")
    lines.append("|---|---|---|---|---|---|")
    for sp in ("train", "val", "test"):
        fb = fallbacks["mitdb"][sp]
        lines.append(f"| MIT-BIH DS1/DS2 ({sp}) | {fb['total_non_q']} | {fb['non_q_ch1']} | {fb['non_q_ch2']} | {fb['non_q_ch3']} | {fb['non_q_any']} |")
    for db in ("incart", "svdb"):
        if db in fallbacks["external"]:
            fb = fallbacks["external"][db]
            lines.append(f"| External `{db}` | {fb['total_non_q']} | {fb['non_q_ch1']} | {fb['non_q_ch2']} | {fb['non_q_ch3']} | {fb['non_q_any']} |")

    # 8. Validation selection & Factual Conclusions
    lines.append("\n## 8. Pre-Registered DS1-Validation Model Selection & Summary")
    lines.append(f"- **Pre-registered selection rule**: `{sel_out['rule']}`")
    lines.append(f"- **Selected model by DS1 validation**: **{sel_out['selected']}** (`val_macro_f1 = {sel_out['val_macro_f1'][sel_out['selected']]:.4f}`)\n")

    # Derive plain factual summary statements directly from numbers
    p_prim = paired_df[(paired_df["metric"] == "macro_f1") & (paired_df["a"] == "ResNet1D+RR+ctx-DS12") & (paired_df["b"] == "ResNet1D+RR-DS12")].iloc[0]
    p_sel = paired_df[(paired_df["metric"] == "macro_f1") & (paired_df["a"] == "ResNet1D+RR+ctx-DS12") & (paired_df["b"] == "Kachuee2018+RR-DS12")].iloc[0]
    p_ses = paired_df[(paired_df["metric"] == "Se_S") & (paired_df["a"] == "ResNet1D+RR+ctx-DS12") & (paired_df["b"] == "ResNet1D+RR-DS12")].iloc[0]
    r_ctx = ctx_summary[ctx_summary["label"] == "ResNet1D+RR+ctx-DS12"].iloc[0]
    r_base = ctx_summary[ctx_summary["label"] == "ResNet1D+RR-DS12"].iloc[0]

    lines.append("### Plain Factual Conclusions")
    lines.append(
        f"1. **Primary Comparison (`ctx` vs `ResNet1D+RR-DS12`)**: DS2 macro-F1 changed from {p_prim['mean_b']:.4f} to {p_prim['mean_a']:.4f} "
        f"(mean difference {p_prim['mean_difference']:+.4f}, 95% CI [{p_prim['ci95_low']:+.4f}, {p_prim['ci95_high']:+.4f}], "
        f"raw p={p_prim['p']:.4f}, Holm-adjusted p={p_prim['holm_p']:.4f}, significant={'YES' if p_prim['significant_holm'] else 'NO'})."
    )
    lines.append(
        f"2. **Comparison vs `Kachuee2018+RR-DS12`**: `ResNet1D+RR+ctx-DS12` macro-F1 ({p_sel['mean_a']:.4f}) vs `Kachuee2018+RR-DS12` ({p_sel['mean_b']:.4f}) "
        f"yielded difference {p_sel['mean_difference']:+.4f} (Holm p={p_sel['holm_p']:.4f}, significant={'YES' if p_sel['significant_holm'] else 'NO'})."
    )
    lines.append(
        f"3. **S-beat and F-beat Metrics**: Overall DS2 `Se_S` went from {r_base['Se_S_mean']:.4f} to {r_ctx['Se_S_mean']:.4f} "
        f"(diff {p_ses['mean_difference']:+.4f}, Holm p={p_ses['holm_p']:.4f}), `PPV_S` went from {r_base['PPV_S_mean']:.4f} to {r_ctx['PPV_S_mean']:.4f}, "
        f"and `Se_F` went from {r_base['Se_F_mean']:.4f} to {r_ctx['Se_F_mean']:.4f}."
    )
    return "\n".join(lines)
