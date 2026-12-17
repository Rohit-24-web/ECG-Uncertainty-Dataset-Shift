"""Single-run experiment driver: train -> calibrate -> uncertainty -> reject -> OOD.

One call = one (model, seed, variant) triple = one experiment_id. Results are
written per experiment_id so seeds never overwrite each other, and `resume=True`
skips runs whose result JSON already exists (Kaggle sessions time out).
"""
from __future__ import annotations

import time

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.mitbih import ECGData, class_weights
from src.evaluation.metrics import classification_metrics, macro_auroc, softmax
from src.models.architectures import build_model
from src.training.trainer import Trainer, predict_logits
from src.uncertainty.calibration import TemperatureScaler, calibration_report
from src.uncertainty.mc_dropout import (deterministic_uncertainty, get_score,
                                        mc_dropout_predict)
from src.uncertainty.ood import ood_detection_report, uncertainty_histograms
from src.uncertainty.rejection import (RejectionPolicy, accuracy_at_coverage_levels,
                                       evaluate_rejection, risk_coverage_curve,
                                       select_threshold)
from src.utils import count_parameters, make_experiment_id, set_seed

# Ablation variants (Section 16). All reuse ECGNet so the comparison is fair.
ABLATION_VARIANTS: Dict[str, Dict] = {
    "A_cnn":                 {"use_attention": False, "dropout": 0.0, "mc": False, "reject": False},
    "B_cnn_attn":            {"use_attention": True,  "dropout": 0.0, "mc": False, "reject": False},
    "C_cnn_attn_drop_nomc":  {"use_attention": True,  "dropout": None, "mc": False, "reject": False},
    "D_cnn_attn_mcdropout":  {"use_attention": True,  "dropout": None, "mc": True,  "reject": False},
    "E_full_with_rejection": {"use_attention": True,  "dropout": None, "mc": True,  "reject": True},
}


class BudgetExceeded(Exception):
    """Raised instead of starting a new training run after the wall-clock deadline."""


def run_single(model_name: str, seed: int, data: ECGData, cfg, io,
               device: torch.device, X_ood: Optional[np.ndarray] = None,
               variant: Optional[str] = None, tag: str = "",
               epochs: Optional[int] = None, resume: bool = True,
               verbose: bool = True, deadline: Optional[float] = None) -> Dict:
    """Train and fully evaluate one model. Returns the result dict (also saved).

    deadline: optional time.time() value. A run that is already complete is always
    returned; a run that still has to be trained is NOT started once the deadline has
    passed (BudgetExceeded), so a session can stop cleanly before Kaggle kills it.
    """
    exp_id = make_experiment_id(model_name, seed, tag or (variant or ""))
    if resume and io.has_result(exp_id, require_checkpoint=True):
        if verbose:
            print(f"[skip] {exp_id} already complete")
        return io.load_json("logs", f"{exp_id}_result.json")
    if deadline is not None and time.time() > deadline:
        raise BudgetExceeded(exp_id)

    set_seed(seed, cfg.experiment.deterministic)
    names = list(cfg.data.class_names)
    nc = cfg.data.num_classes

    # ---- model (variant overrides feed the ablation) -------------------- #
    overrides: Dict = {}
    v = ABLATION_VARIANTS.get(variant, {}) if variant else {}
    if "use_attention" in v and model_name == "ECGNet":
        overrides["use_attention"] = v["use_attention"]
    if v.get("dropout") is not None:
        overrides["dropout"] = v["dropout"]
    model = build_model(model_name, cfg, **overrides)
    pinfo = count_parameters(model)
    if verbose:
        print(f"[{exp_id}] {model_name} variant={variant or '-'} "
              f"params={pinfo['parameters']:,} ({pinfo['approx_size_mb']} MB)")

    # ---- train (validation only; test never seen) ----------------------- #
    cw = (class_weights(data.y_train, nc,
                        power=cfg.training.get("class_weight_power", 1.0))
          if cfg.training.imbalance == "class_weight" else None)
    trainer = Trainer(model, cfg, device, class_weights=cw,
                      checkpoint_path=io.checkpoint_path(exp_id),
                      log_path=io.path("logs", f"{exp_id}_train.json"),
                      verbose=verbose)
    if resume:
        trainer.maybe_resume()
    train_out = trainer.fit(data.X_train, data.y_train, data.X_val, data.y_val,
                            seed=seed, epochs=epochs)

    # ---- deterministic logits ------------------------------------------- #
    bs = cfg.training.eval_batch_size
    val_logits = predict_logits(model, data.X_val, device, bs)
    test_logits = predict_logits(model, data.X_test, device, bs)
    test_probs_raw = softmax(test_logits)
    test_preds = test_probs_raw.argmax(1)

    metrics = classification_metrics(data.y_test, test_preds, nc, names)
    metrics["macro_auroc"] = macro_auroc(data.y_test, test_probs_raw, nc)
    metrics["prediction_mode"] = "single_pass_softmax"

    # Train / validation performance of the SAME selected checkpoint, so the
    # generalisation gap can be reported (Reviewer 4, comment 3).
    train_logits = predict_logits(model, data.X_train, device, bs)
    split_metrics = {
        split: {k: v for k, v in classification_metrics(y, lg.argmax(1), nc, names).items()
                if k in ("macro_f1", "balanced_accuracy", "accuracy")}
        for split, y, lg in (("train", data.y_train, train_logits),
                             ("val", data.y_val, val_logits),
                             ("test", data.y_test, test_logits))}
    split_metrics["gap_train_minus_test_macro_f1"] = (
        split_metrics["train"]["macro_f1"] - split_metrics["test"]["macro_f1"])

    # ---- calibration: temperature fitted on VALIDATION ONLY -------------- #
    cal_raw = calibration_report(test_probs_raw, data.y_test, nc,
                                 cfg.uncertainty.calibration_bins)
    scaler, cal_temp = None, None
    if cfg.uncertainty.temperature_scaling:
        scaler = TemperatureScaler()
        scaler.fit(val_logits, data.y_val)
        cal_temp = calibration_report(scaler.transform(test_logits), data.y_test, nc,
                                      cfg.uncertainty.calibration_bins)

    # ---- uncertainty ----------------------------------------------------- #
    use_mc = v.get("mc", True)
    mc_n = cfg.uncertainty.mc_samples
    score_name = cfg.uncertainty.primary_score
    if use_mc:
        unc_val = mc_dropout_predict(model, data.X_val, device, mc_n, bs)
        unc_test = mc_dropout_predict(model, data.X_test, device, mc_n, bs)
    else:
        unc_val = deterministic_uncertainty(softmax(val_logits))
        unc_test = deterministic_uncertainty(test_probs_raw)

    val_correct = (unc_val["predictions"] == data.y_val)
    test_correct = (unc_test["predictions"] == data.y_test)

    # ---- rejection: threshold from VALIDATION, frozen -------------------- #
    policy = select_threshold(get_score(unc_val, score_name), val_correct,
                              cfg.rejection.target_selective_risk, score_name)
    # Ablation arms A-D evaluate at FULL coverage; only arm E applies the
    # rejection stage. Without this the D and E rows are byte-identical.
    apply_rejection = v.get("reject", True)
    if not apply_rejection:
        policy = RejectionPolicy(
            threshold=float("inf"), score_name=score_name,
            target_selective_risk=float("nan"),
            achieved_val_coverage=1.0,
            achieved_val_risk=float(1.0 - val_correct.mean()),
            fitted_on="not_applied (full coverage arm)")
    rej = evaluate_rejection(data.y_test, unc_test["predictions"],
                             get_score(unc_test, score_name), policy, nc, names)
    rc = risk_coverage_curve(get_score(unc_test, score_name), test_correct)
    cov_table = accuracy_at_coverage_levels(get_score(unc_test, score_name), test_correct)

    # ---- OOD ------------------------------------------------------------- #
    ood_block = None
    if X_ood is not None and len(X_ood):
        unc_ood = (mc_dropout_predict(model, X_ood, device, mc_n, bs) if use_mc
                   else deterministic_uncertainty(
                       softmax(predict_logits(model, X_ood, device, bs))))
        id_s = get_score(unc_test, score_name)
        ood_s = get_score(unc_ood, score_name)
        ood_block = {
            "detection": ood_detection_report(id_s, ood_s, score_name),
            "histograms": uncertainty_histograms(id_s, ood_s),
            "ood_accept_rate_under_frozen_policy": float(policy.apply(ood_s).mean()),
            "ood_mean_confidence": float(unc_ood["confidence"].mean()),
            "ood_predicted_class_distribution": {
                names[c]: int((unc_ood["predictions"] == c).sum()) for c in range(nc)},
        }
        io.save_npz("predictions", f"{exp_id}_ood.npz",
                    scores=ood_s, predictions=unc_ood["predictions"],
                    confidence=unc_ood["confidence"])

    # Classification metrics under MC averaging. These are what the rejection
    # block operates on, so reporting only the single-pass numbers next to a
    # selective accuracy computed from MC predictions is internally inconsistent.
    metrics_mc = classification_metrics(data.y_test, unc_test["predictions"], nc, names)
    metrics_mc["macro_auroc"] = macro_auroc(data.y_test, unc_test["mean_probs"], nc)
    metrics_mc["prediction_mode"] = f"mc_dropout_mean_{mc_n if use_mc else 1}_passes"
    metrics_mc["macro_f1_delta_vs_single_pass"] = (
        metrics_mc["macro_f1"] - metrics["macro_f1"])
    metrics_mc["accuracy_delta_vs_single_pass"] = (
        metrics_mc["accuracy"] - metrics["accuracy"])

    result = {
        "experiment_id": exp_id, "model": model_name, "variant": variant,
        "seed": seed, "tag": tag,
        "model_info": pinfo,
        "training": {k: val for k, val in train_out.items() if k != "history"},
        "test_metrics": metrics,
        "test_metrics_mc": metrics_mc,
        "split_metrics": split_metrics,
        "rejection_applied": apply_rejection,
        "calibration_raw": cal_raw,
        "calibration_temperature_scaled": cal_temp,
        "temperature": scaler.to_dict() if scaler else None,
        "uncertainty_score": score_name,
        "mc_samples": mc_n if use_mc else 1,
        "rejection_policy": policy.to_dict(),
        "rejection": rej,
        "risk_coverage": rc,
        "accuracy_at_coverage": cov_table,
        "ood": ood_block,
        "split_info": data.split_info.to_dict(),
    }
    io.save_json(result, "logs", f"{exp_id}_result.json")
    io.save_json(train_out["history"], "logs", f"{exp_id}_history.json")
    io.save_npz("predictions", f"{exp_id}_test.npz",
                y_true=data.y_test, y_pred=unc_test["predictions"],
                probs=unc_test["mean_probs"], confidence=unc_test["confidence"],
                score=get_score(unc_test, score_name))
    if verbose:
        print(f"  macro-F1 {metrics['macro_f1']:.4f} | bal-acc "
              f"{metrics['balanced_accuracy']:.4f} | ECE {cal_raw['ece']:.4f} | "
              f"cov {rej['coverage']:.3f} sel-acc "
              f"{rej['selective_accuracy']:.4f}" if rej["selective_accuracy"]
              is not None else "")
    return result


def run_svm(seed: int, data: ECGData, cfg, io, X_ood: Optional[np.ndarray] = None,
            resume: bool = True, verbose: bool = True) -> Dict:
    """SVM baseline on the identical inputs, identical splits, identical metrics."""
    from src.models.svm_baseline import fit_predict_svm

    exp_id = make_experiment_id("SVM", seed, "baseline")
    if resume and io.has_result(exp_id):
        if verbose:
            print(f"[skip] {exp_id}")
        return io.load_json("logs", f"{exp_id}_result.json")

    set_seed(seed, cfg.experiment.deterministic)
    names = list(cfg.data.class_names)
    nc = cfg.data.num_classes
    evals = [data.X_val, data.X_test] + ([X_ood] if X_ood is not None else [])
    preds, probs, meta = fit_predict_svm(data.X_train, data.y_train, evals, seed=seed)

    val_probs, test_probs = probs[0], probs[1]
    metrics = classification_metrics(data.y_test, preds[1], nc, names)
    metrics["macro_auroc"] = macro_auroc(data.y_test, test_probs, nc)
    cal = calibration_report(test_probs, data.y_test, nc, cfg.uncertainty.calibration_bins)

    unc_val = deterministic_uncertainty(val_probs)
    unc_test = deterministic_uncertainty(test_probs)
    score_name = cfg.uncertainty.primary_score
    policy = select_threshold(get_score(unc_val, score_name),
                              unc_val["predictions"] == data.y_val,
                              cfg.rejection.target_selective_risk, score_name)
    rej = evaluate_rejection(data.y_test, preds[1], get_score(unc_test, score_name),
                             policy, nc, names)
    rc = risk_coverage_curve(get_score(unc_test, score_name), preds[1] == data.y_test)
    cov_table = accuracy_at_coverage_levels(get_score(unc_test, score_name),
                                            preds[1] == data.y_test)

    ood_block = None
    if X_ood is not None and len(X_ood):
        unc_ood = deterministic_uncertainty(probs[2])
        ood_block = {"detection": ood_detection_report(
            get_score(unc_test, score_name), get_score(unc_ood, score_name), score_name)}

    result = {"experiment_id": exp_id, "model": "SVM", "variant": None, "seed": seed,
              "model_info": meta, "test_metrics": metrics, "calibration_raw": cal,
              "calibration_temperature_scaled": None, "temperature": None,
              "uncertainty_score": score_name, "mc_samples": 1,
              "rejection_policy": policy.to_dict(), "rejection": rej,
              "risk_coverage": rc, "accuracy_at_coverage": cov_table,
              "ood": ood_block, "split_info": data.split_info.to_dict()}
    io.save_json(result, "logs", f"{exp_id}_result.json")
    if verbose:
        print(f"[{exp_id}] SVM macro-F1 {metrics['macro_f1']:.4f}")
    return result
