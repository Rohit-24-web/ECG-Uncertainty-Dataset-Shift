"""Part III: the technical reviewer points that need NEW training or NEW data.

Everything here is resumable and writes incrementally. Nothing here re-runs the 97
original experiments: they are reused as the "default configuration" arm wherever the
comparison is like-for-like (same split, same seed, same configuration).

  hpo_search             validation-only hyper-parameter search per architecture     (R4.4)
  run_protocol           train/evaluate a set of (model, config, seeds) as one arm
  run_sngp               SNGP (spectral norm + RFF Gaussian-process head)            (R1.1)
  sngp_detection         SNGP scores in the same detector-benchmark format           (R1.1, R3.2)
  prepare_ds12           raw MIT-BIH, de Chazal DS1/DS2 inter-patient split          (patient-independent)
  external_classification  all-class beat-level accuracy on INCART / SVDB           (R1.2, R3.3)
  compare_arms           seed-paired comparison of two arms                          (R4.4, R2.2, R3.2)
  section                records RUNNING / COMPLETE / PARTIAL / FAILED per section

Status discipline: a section that stopped on its time budget is PARTIAL, a section that
raised is FAILED with its traceback, and neither is ever reported as complete.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from experiments.run_experiment import BudgetExceeded, run_single
from experiments.run_sweeps import flatten
from src.data.mitbih import ECGData, SplitInfo, class_weights
from src.evaluation.metrics import classification_metrics
from src.models.architectures import build_model
from src.training.trainer import Trainer
from src.utils import make_experiment_id, set_seed

OUR_MODELS = ("ECGNet", "PlainCNN1D", "BiLSTM", "ResNet1D")
PUBLISHED = ("Kachuee2018", "Acharya2017")


# --------------------------------------------------------------------------- #
# section status
# --------------------------------------------------------------------------- #
def _atomic_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


class _Section:
    def __init__(self, io, name: str):
        self.io, self.name = io, name
        self.status, self.detail = "COMPLETE", ""

    def partial(self, detail: str) -> None:
        self.status, self.detail = "PARTIAL", detail

    def skipped(self, detail: str) -> None:
        self.status, self.detail = "SKIPPED", detail

    def note(self, detail: str) -> None:
        self.detail = detail


def _status_path(io) -> Path:
    return io.path("logs", "round2_sections.json")


def section_status(io) -> Dict:
    p = _status_path(io)
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:  # noqa: BLE001
        return {}


def _set_status(io, name: str, **rec) -> None:
    st = section_status(io)
    st[name] = {**st.get(name, {}), **rec, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    _atomic_json(st, _status_path(io))


@contextlib.contextmanager
def section(io, name: str):
    """Run one Part III section. Exceptions are recorded and swallowed so the remaining
    sections still run; the coverage report shows the section as FAILED."""
    s = _Section(io, name)
    _set_status(io, name, status="RUNNING", detail="")
    t0 = time.time()
    try:
        yield s
    except BudgetExceeded as exc:
        s.partial(f"time budget reached before {exc}; finished work is saved, re-run to resume")
    except Exception as exc:  # noqa: BLE001
        s.status, s.detail = "FAILED", f"{exc!r}"
        _set_status(io, name, traceback=traceback.format_exc())
        print(f"*** section {name} FAILED: {exc!r} - continuing with the next section")
    _set_status(io, name, status=s.status, detail=s.detail,
                minutes=round((time.time() - t0) / 60, 1))
    print(f"[{name}] {s.status}{' - ' + s.detail if s.detail else ''}")


# --------------------------------------------------------------------------- #
# hyper-parameters
# --------------------------------------------------------------------------- #
DEFAULT_HP = {"learning_rate": 1e-3, "weight_decay": 1e-4, "dropout": 0.3,
              "batch_size": 256, "class_weight_power": 0.5}
SEARCH_SPACE = {"learning_rate": [3e-4, 1e-3, 3e-3],
                "weight_decay": [0.0, 1e-4, 1e-3],
                "dropout": [0.1, 0.3, 0.5],
                "batch_size": [128, 256],
                "class_weight_power": [0.25, 0.5, 1.0]}
NO_DROPOUT_MODELS = PUBLISHED          # dropout is not part of their published design


def hp_key(hp: Dict) -> str:
    return hashlib.sha1(json.dumps(hp, sort_keys=True).encode()).hexdigest()[:6]


def apply_hp(cfg, hp: Dict):
    c = copy.deepcopy(cfg)
    c.training.learning_rate = float(hp["learning_rate"])
    c.training.weight_decay = float(hp["weight_decay"])
    c.training.batch_size = int(hp["batch_size"])
    c.training.class_weight_power = float(hp["class_weight_power"])
    c.model.dropout = float(hp["dropout"])
    return c


def trial_grid(model: str, n_trials: int, seed: int = 2026) -> List[Dict]:
    """Trial 0 is the configuration the original 97 runs used; the rest are distinct
    random draws from SEARCH_SPACE, fixed by (seed, model) so a resumed search draws the
    same trials."""
    space = dict(SEARCH_SPACE)
    if model in NO_DROPOUT_MODELS:
        space["dropout"] = [DEFAULT_HP["dropout"]]          # ignored by the model anyway
    rng = np.random.default_rng(seed + int(hashlib.sha1(model.encode()).hexdigest()[:6], 16))
    keys = sorted(space)
    combos = [dict(zip(keys, vals)) for vals in
              np.array(np.meshgrid(*[np.arange(len(space[k])) for k in keys])).T.reshape(-1, len(keys))]
    combos = [{k: space[k][int(i)] for k, i in c.items()} for c in combos]
    combos = [c for c in combos if c != DEFAULT_HP]
    order = rng.permutation(len(combos))
    out = [dict(DEFAULT_HP)] + [combos[i] for i in order[:max(0, n_trials - 1)]]
    return out


def _fit(model_name: str, cfg, data: ECGData, io, device, exp_id: str, seed: int,
         epochs: Optional[int] = None, verbose: bool = False) -> Dict:
    """Train once with validation-based early stopping. A finished fit (its train log
    exists) is never trained again - resuming one would keep training past early stop."""
    log = io.path("logs", f"{exp_id}_train.json")
    if log.exists() and io.checkpoint_path(exp_id).with_suffix(".best.pt").exists():
        return json.loads(log.read_text())
    set_seed(seed, cfg.experiment.deterministic)
    model = build_model(model_name, cfg)
    nc = cfg.data.num_classes
    cw = (class_weights(data.y_train, nc, power=cfg.training.get("class_weight_power", 1.0))
          if cfg.training.imbalance == "class_weight" else None)
    tr = Trainer(model, cfg, device, class_weights=cw, checkpoint_path=io.checkpoint_path(exp_id),
                 log_path=log, verbose=verbose)
    tr.maybe_resume()
    return tr.fit(data.X_train, data.y_train, data.X_val, data.y_val, seed=seed, epochs=epochs)


def hpo_search(models: Sequence[str], data: ECGData, cfg, io, device, scope: str,
               n_trials: int = 12, epochs: int = 30, patience: int = 6, seed: int = 0,
               deadline: Optional[float] = None, verbose: bool = True) -> Dict[str, Dict]:
    """Random search on VALIDATION macro-F1 only (the test split is never touched).

    Writes tables/hpo_<scope>_trials.csv after every trial and logs/hpo_<scope>_best.json.
    Returns {model: best hp}. Raises BudgetExceeded (after saving) if the deadline passes.
    """
    csv = io.path("tables", f"hpo_{scope}_trials.csv")
    done = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    have = {(r["model"], r["hp_key"]) for r in done}
    for m in models:
        for t, hp in enumerate(trial_grid(m, n_trials)):
            k = hp_key(hp)
            if (m, k) in have:
                continue
            if deadline is not None and time.time() > deadline:
                _write_best(done, io, scope)
                raise BudgetExceeded(f"hpo {scope} {m} trial {t}")
            c = apply_hp(cfg, hp)
            c.training.epochs, c.training.patience = int(epochs), int(patience)
            exp_id = make_experiment_id(m, seed, f"hpo_{scope}_{k}")
            out = _fit(m, c, data, io, device, exp_id, seed)
            rec = {"model": m, "trial": t, "hp_key": k, **hp, "is_default": hp == DEFAULT_HP,
                   "val_macro_f1": float(out.get("best_val_macro_f1", np.nan)),
                   "best_epoch": out.get("best_epoch"), "epochs_run": out.get("epochs_run"),
                   "train_time_s": out.get("train_time_s"), "experiment_id": exp_id}
            done.append(rec)
            have.add((m, k))
            pd.DataFrame(done).to_csv(csv, index=False)
            if verbose:
                print(f"  [hpo {scope}] {m:<12} trial {t:>2}  val macro-F1 "
                      f"{rec['val_macro_f1']:.4f}  {hp}")
    return _write_best(done, io, scope)


def _write_best(done: List[Dict], io, scope: str) -> Dict[str, Dict]:
    best: Dict[str, Dict] = {}
    if done:
        df = pd.DataFrame(done)
        for m, g in df.groupby("model"):
            r = g.sort_values(["val_macro_f1", "is_default"], ascending=[False, False]).iloc[0]
            best[m] = {"hp": {k: (int(r[k]) if k == "batch_size" else float(r[k]))
                              for k in DEFAULT_HP},
                       "val_macro_f1": float(r["val_macro_f1"]),
                       "default_val_macro_f1": (float(g.loc[g["is_default"], "val_macro_f1"].iloc[0])
                                                if g["is_default"].any() else None),
                       "n_trials": int(len(g)), "is_default": bool(r["is_default"])}
    _atomic_json(best, io.path("logs", f"hpo_{scope}_best.json"))
    return best


def load_best_hp(io, scope: str) -> Dict[str, Dict]:
    p = io.path("logs", f"hpo_{scope}_best.json")
    return json.loads(p.read_text()) if p.exists() else {}


# --------------------------------------------------------------------------- #
# training arms
# --------------------------------------------------------------------------- #
def run_protocol(arms: Iterable[Dict], data: ECGData, io, device, X_ood=None,
                 deadline: Optional[float] = None, verbose: bool = True) -> List[Dict]:
    """arms: dicts with model, cfg, seeds, tag, label. Each (model, seed, tag) is one
    experiment id, so finished runs are skipped. Returns flattened rows with `label`."""
    rows = []
    for arm in arms:
        for s in arm["seeds"]:
            if arm["model"] == "SNGP_ResNet1D":
                r = run_sngp(s, data, arm["cfg"], io, device, X_ood=X_ood, tag=arm["tag"],
                             deadline=deadline, verbose=verbose)
            else:
                r = run_single(arm["model"], s, data, arm["cfg"], io, device, X_ood=X_ood,
                               tag=arm["tag"], resume=True, verbose=verbose, deadline=deadline)
            row = flatten(r)
            row.update(label=arm["label"], protocol=arm.get("protocol", ""),
                       hp_key=arm.get("hp_key", ""))
            rows.append(row)
            pd.DataFrame(rows).to_csv(io.path("tables", f"{arm.get('table', 'round2_runs')}.csv"),
                                      index=False)
    return rows


def kachuee_published_cfg(cfg, n_train: int):
    """Kachuee et al. 2018 training recipe: Adam, lr 1e-3, batch 128, lr x0.75 every 10,000
    iterations, no class weighting. Early stopping on validation is kept so the test set
    stays unseen."""
    c = copy.deepcopy(cfg)
    c.training.optimizer, c.training.learning_rate, c.training.weight_decay = "adam", 1e-3, 0.0
    c.training.batch_size, c.training.imbalance = 128, "none"
    c.training.scheduler, c.training.step_gamma = "step", 0.75
    c.training.step_size_epochs = max(1, round(10000 / int(np.ceil(n_train / 128))))
    return c


# --------------------------------------------------------------------------- #
# SNGP
# --------------------------------------------------------------------------- #
def run_sngp(seed: int, data: ECGData, cfg, io, device, X_ood=None, tag: str = "sngp",
             deadline: Optional[float] = None, verbose: bool = True) -> Dict:
    """Train SNGP-ResNet1D, fit its Laplace covariance, evaluate like run_single."""
    from src.evaluation.metrics import macro_auroc
    from src.models.sngp import fit_covariance, sngp_predict
    from src.uncertainty.calibration import calibration_report
    from src.uncertainty.ood import ood_detection_report
    from src.uncertainty.rejection import (accuracy_at_coverage_levels, evaluate_rejection,
                                           risk_coverage_curve, select_threshold)
    from src.uncertainty.shift_detectors import entropy

    exp_id = make_experiment_id("SNGP_ResNet1D", seed, tag)
    if io.has_result(exp_id, require_checkpoint=True):
        r = io.load_json("logs", f"{exp_id}_result.json")
        if r.get("covariance_fitted"):
            if verbose:
                print(f"[skip] {exp_id} already complete")
            return r
    if deadline is not None and time.time() > deadline and \
            not io.path("logs", f"{exp_id}_train.json").exists():
        raise BudgetExceeded(exp_id)

    train_out = _fit("SNGP_ResNet1D", cfg, data, io, device, exp_id, seed, verbose=verbose)
    model = build_model("SNGP_ResNet1D", cfg).to(device)
    best = io.checkpoint_path(exp_id).with_suffix(".best.pt")
    ck = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    fit_covariance(model, data.X_train, device, cfg.training.eval_batch_size)
    torch.save({"model_state": model.state_dict(), "epoch": ck.get("epoch"),
                "score": ck.get("score"), "covariance_fitted": True}, best)

    nc, names = cfg.data.num_classes, list(cfg.data.class_names)
    bs = cfg.training.eval_batch_size
    p_val, v_val = sngp_predict(model, data.X_val, device, bs)
    p_te, v_te = sngp_predict(model, data.X_test, device, bs)
    pred = p_te.argmax(1)
    metrics = classification_metrics(data.y_test, pred, nc, names)
    metrics["macro_auroc"] = macro_auroc(data.y_test, p_te, nc)
    metrics["prediction_mode"] = "sngp_mean_field"
    cal = calibration_report(p_te, data.y_test, nc, cfg.uncertainty.calibration_bins)
    s_val, s_te = entropy(p_val), entropy(p_te)
    policy = select_threshold(s_val, p_val.argmax(1) == data.y_val,
                              cfg.rejection.target_selective_risk, "sngp_entropy")
    rej = evaluate_rejection(data.y_test, pred, s_te, policy, nc, names)
    correct = pred == data.y_test
    ood_block = None
    if X_ood is not None and len(X_ood):
        p_o, v_o = sngp_predict(model, X_ood, device, bs)
        ood_block = {"detection": ood_detection_report(s_te, entropy(p_o), "sngp_entropy"),
                     "detection_variance": ood_detection_report(v_te, v_o, "sngp_variance"),
                     "ood_accept_rate_under_frozen_policy": float(policy.apply(entropy(p_o)).mean())}
    result = {"experiment_id": exp_id, "model": "SNGP_ResNet1D", "variant": None, "seed": seed,
              "tag": tag, "training": {k: v for k, v in train_out.items() if k != "history"},
              "covariance_fitted": True, "test_metrics": metrics, "calibration_raw": cal,
              "calibration_temperature_scaled": None, "uncertainty_score": "sngp_entropy",
              "rejection_policy": policy.to_dict(), "rejection": rej,
              "risk_coverage": risk_coverage_curve(s_te, correct),
              "risk_coverage_variance": risk_coverage_curve(v_te, correct),
              "accuracy_at_coverage": accuracy_at_coverage_levels(s_te, correct),
              "ood": ood_block, "split_info": data.split_info.to_dict()}
    io.save_json(result, "logs", f"{exp_id}_result.json")
    io.save_npz("predictions", f"{exp_id}_test.npz", y_true=data.y_test, y_pred=pred,
                probs=p_te, score=s_te, variance=v_te)
    if verbose:
        print(f"[{exp_id}] SNGP macro-F1 {metrics['macro_f1']:.4f}  ECE {cal['ece']:.4f}")
    return result


def sngp_detection(sngp_rows: List[Dict], data: ECGData, external_sets: Dict, cfg, io, device,
                   test_records: Optional[np.ndarray] = None, n_boot: int = 1000,
                   table: str = "round2_sngp_detection_raw") -> pd.DataFrame:
    """SNGP scores against each external set, in the detector-benchmark column layout."""
    from experiments.revision_detectors import RAW_COLUMNS
    from src.models.sngp import sngp_predict
    from src.uncertainty.shift_detectors import entropy
    from src.uncertainty.stratified_auroc import cluster_bootstrap_auroc, mixture_decomposition

    path = io.path("tables", f"{table}.csv")
    out = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(str(r["model"]), str(r["seed"]), str(r["external"])) for r in out}
    if test_records is None:
        test_records = np.arange(len(data.y_test))
    classes = range(int(cfg.data.num_classes))
    for r in sngp_rows:
        lab = str(r.get("label") or r["model"])
        need = [e for e in external_sets if (lab, str(r["seed"]), e) not in done]
        if not need:
            continue
        m = build_model("SNGP_ResNet1D", cfg).to(device)
        ck = torch.load(io.checkpoint_path(r["experiment_id"]).with_suffix(".best.pt"),
                        map_location=device, weights_only=False)
        m.load_state_dict(ck["model_state"])
        p_s, v_s = sngp_predict(m, data.X_test, device)
        src = {"sngp_entropy": entropy(p_s), "sngp_variance": v_s}
        for e in need:
            X_e, y_e, rec_e = external_sets[e]
            p_e, v_e = sngp_predict(m, X_e, device)
            ext = {"sngp_entropy": entropy(p_e), "sngp_variance": v_e}
            lab_e = y_e if y_e is not None else p_e.argmax(1)
            for det in src:
                dec = mixture_decomposition(src[det], data.y_test, ext[det], lab_e, classes)
                cb = cluster_bootstrap_auroc(src[det], test_records, ext[det], rec_e, n_boot=n_boot)
                out.append({"model": lab, "seed": r["seed"], "external": e, "detector": det,
                            "auroc_all": dec["auroc_direct"], "auroc_ci_low": cb["ci_low"],
                            "auroc_ci_high": cb["ci_high"],
                            "auroc_normal_only": dec["class_matched"].get(0),
                            "auroc_stratified": dec["auroc_stratified"],
                            "composition_bias": dec["composition_bias"],
                            "external_labels": "beat annotations" if y_e is not None
                            else "PREDICTED (proxy, not ground truth)"})
        pd.DataFrame(out, columns=RAW_COLUMNS).to_csv(path, index=False)
    return pd.DataFrame(out, columns=RAW_COLUMNS)


# --------------------------------------------------------------------------- #
# DS1 / DS2
# --------------------------------------------------------------------------- #
DS_CLASSES = ["N", "S", "V", "F"]       # Q is essentially absent once paced records go


def ds12_cfg(cfg):
    c = copy.deepcopy(cfg)
    c.data.num_classes = 4
    c.data.class_names = list(DS_CLASSES)
    c.data.class_names_long = ["Normal", "Supraventricular ectopic", "Ventricular ectopic", "Fusion"]
    return c


def _record_beats(db_dir: Path, rid: str, cfg, cache: Path):
    from src.data.beat_annotated import load_annotated
    f = cache / f"{rid}.npz"
    if f.exists():
        z = np.load(f)
        return z["X"], z["y"]
    bs = load_annotated(db_dir, "mitdb", cfg, records=[rid])
    np.savez_compressed(f, X=bs.X.astype(np.float32), y=bs.y.astype(np.int64))
    return bs.X, bs.y


def prepare_ds12(cfg, io, data_root, work_dir, allow_download: bool = True,
                 n_val_records: int = 5, seed: int = 0, verbose: bool = True):
    """Raw MIT-BIH -> de Chazal et al. (2004) inter-patient protocol.

    DS1 (22 records) is split BY RECORD into train and validation; DS2 (22 other
    patients) is the test set. The four paced records are excluded, as in the protocol.
    Class Q is dropped (a handful of beats outside paced records) and the task is the
    standard four-class N/S/V/F problem. Validation records are chosen deterministically
    so validation contains N, S and V beats while train keeps most of every class.

    Returns (ECGData, summary) or (None, summary) when the records are not obtainable.
    """
    from src.data.annotated_sources import acquire
    from src.data.beat_annotated import DS1, DS2

    st = acquire("mitdb", search_root=data_root, work_dir=work_dir, max_records=0,
                 allow_download=allow_download, per_record_timeout_s=600,
                 total_timeout_s=7200, verbose=verbose)
    have = set(st.records_available or [])
    missing = sorted(set(DS1 + DS2) - have)
    summary = {"source_status": st.status, "directory": st.directory, "missing_records": missing}
    if not st.usable or missing:
        summary["status"] = "UNAVAILABLE"
        _atomic_json(summary, io.path("logs", "ds12_summary.json"))
        return None, summary

    cache = io.cache / "ds12"
    cache.mkdir(parents=True, exist_ok=True)
    beats = {r: _record_beats(Path(st.directory), r, cfg, cache) for r in DS1 + DS2}
    counts = {r: np.bincount(y, minlength=5) for r, (_, y) in beats.items()}
    tot = sum(counts[r] for r in DS1)
    rng = np.random.default_rng(seed)
    val = None
    for _ in range(5000):
        cand = sorted(rng.choice(DS1, n_val_records, replace=False).tolist())
        v = sum(counts[r] for r in cand)
        if all(v[c] >= 20 for c in (0, 1, 2)) and all(
                tot[c] == 0 or (tot[c] - v[c]) / tot[c] >= 0.6 for c in (0, 1, 2, 3)):
            val = cand
            break
    if val is None:                                     # fall back: plain record split
        val = sorted(rng.choice(DS1, n_val_records, replace=False).tolist())
    train = sorted(set(DS1) - set(val))

    def stack(recs):
        X = np.concatenate([beats[r][0] for r in recs])
        y = np.concatenate([beats[r][1] for r in recs])
        rec = np.concatenate([[r] * len(beats[r][1]) for r in recs])
        keep = y < 4
        return X[keep], y[keep], rec[keep]

    (Xtr, ytr, rtr), (Xva, yva, rva), (Xte, yte, rte) = stack(train), stack(val), stack(DS2)
    info = SplitInfo("de_chazal_DS1_DS2_interpatient", True, len(ytr), len(yva), len(yte),
                     n_val_records / len(DS1), seed, f"MIT-BIH raw WFDB ({st.directory})",
                     "Inter-patient: no record (patient) appears in more than one split. "
                     "Paced records 102/104/107/217 excluded; class Q dropped (4 classes).")
    data = ECGData(Xtr, ytr, Xva, yva, Xte, yte, info)
    data.record_test = rte                       # cluster unit for the bootstrap
    summary.update(status="READY", train_records=train, val_records=val, test_records=list(DS2),
                   q_beats_dropped=int(sum(counts[r][4] for r in DS1 + DS2)),
                   class_counts={k: np.bincount(y, minlength=4).tolist()
                                 for k, y in (("train", ytr), ("val", yva), ("test", yte))})
    _atomic_json(summary, io.path("logs", "ds12_summary.json"))
    if verbose:
        print(f"DS1/DS2 ready: train {len(ytr)} beats / {len(train)} records, val {len(yva)} / "
              f"{len(val)}, test {len(yte)} / {len(DS2)}; classes N,S,V,F")
        for k, v in summary["class_counts"].items():
            print(f"   {k:<5} {dict(zip(DS_CLASSES, v))}")
    return data, summary


# --------------------------------------------------------------------------- #
# all-class beat-level evaluation on INCART / SVDB
# --------------------------------------------------------------------------- #
def external_classification(rows: List[Dict], cfg_for, beat_sets: Dict, io, device,
                            mc_samples: int = 20,
                            table: str = "round2_external_classification") -> pd.DataFrame:
    """Every checkpoint in `rows` classifies every INCART / SVDB beat (Q beats excluded:
    they are paced/unclassifiable and absent from the 4-class models).

    cfg_for(row) -> the config the row was trained with (num_classes may be 4 or 5).
    Reports macro-F1 over N,S,V,F, per-class sensitivity (Se) and positive predictivity
    (+P) as in AAMI EC57, accuracy, ECE, how well uncertainty flags errors (AUROC), and
    accuracy when only the most certain 90 % / 80 % of beats are accepted.
    """
    from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
    from src.models.sngp import sngp_predict
    from src.uncertainty.calibration import expected_calibration_error
    from src.uncertainty.mc_dropout import mc_dropout_predict
    from src.uncertainty.rejection import accuracy_at_coverage_levels
    from src.uncertainty.shift_detectors import entropy

    path = io.path("tables", f"{table}_runs.csv")
    out = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(str(r["label"]), str(r["seed"]), str(r["external"])) for r in out}
    for r in rows:
        lab = str(r.get("label") or r["model"])
        need = [db for db in beat_sets if (lab, str(r["seed"]), db) not in done]
        if not need or r.get("model") == "SVM" or r.get("variant"):
            continue
        c = cfg_for(r)
        try:
            m = build_model(r["model"], c).to(device)
            ck = torch.load(io.checkpoint_path(r["experiment_id"]).with_suffix(".best.pt"),
                            map_location=device, weights_only=False)
            m.load_state_dict(ck["model_state"])
        except FileNotFoundError:
            print(f"  no checkpoint for {r['experiment_id']} - skipped")
            continue
        for db in need:
            bs = beat_sets[db]
            keep = bs.y < 4
            X, y = bs.X[keep], bs.y[keep]
            if r["model"] == "SNGP_ResNet1D":
                probs, _ = sngp_predict(m, X, device)
            else:
                probs = mc_dropout_predict(m, X, device, mc_samples,
                                           c.training.eval_batch_size)["mean_probs"]
            pred = probs.argmax(1)
            correct = pred == y
            score = entropy(probs)
            p, rc, _, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3],
                                                            zero_division=0)
            rec = {"label": lab, "model": r["model"], "seed": r["seed"], "external": db,
                   "n_beats": int(len(y)), "n_q_excluded": int((~keep).sum()),
                   "n_records": int(len(np.unique(bs.record[keep]))),
                   "macro_f1_NSVF": float(f1_score(y, pred, labels=[0, 1, 2, 3], average="macro",
                                                   zero_division=0)),
                   "accuracy": float(correct.mean()),
                   "ece": float(expected_calibration_error(probs.max(1), correct)["ece"]),
                   "error_detection_auroc": (float(roc_auc_score(~correct, score))
                                             if 0 < correct.sum() < len(correct) else None)}
            for i, nme in enumerate(DS_CLASSES):
                rec[f"Se_{nme}"], rec[f"PPV_{nme}"], rec[f"n_{nme}"] = float(rc[i]), float(p[i]), int(sup[i])
            for k, v in accuracy_at_coverage_levels(score, correct, [0.9, 0.8]).items():
                rec[k.replace("@", "_at_")] = v
            out.append(rec)
        pd.DataFrame(out).to_csv(path, index=False)
        print(f"  {lab:<28} seed {r['seed']}: " + "  ".join(
            f"{o['external']} F1 {o['macro_f1_NSVF']:.3f}" for o in out[-len(need):]))
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(out)
    if not df.empty:
        num = [c for c in df.columns if c not in ("label", "model", "seed", "external")]
        summ = df.groupby(["external", "label"])[num].agg(["mean", "std"]).round(4)
        summ.columns = [f"{a}_{b}" for a, b in summ.columns]
        summ.reset_index().to_csv(io.path("tables", f"{table}_summary.csv"), index=False)
    return df


def pseudo_label_error(beat_sets: Dict, io) -> pd.DataFrame:
    """What broadcasting a record-level label to every beat would do (Reviewer 1, pt 2)."""
    from src.data.beat_annotated import record_label_broadcast_error
    rows = []
    for db, bs in beat_sets.items():
        for c, nme in ((1, "S"), (2, "V"), (3, "F")):
            r = record_label_broadcast_error(bs, c)
            rows.append({"external": db, "record_label": nme, **r})
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(io.path("tables", "round2_pseudolabel_broadcast_error.csv"), index=False)
    return df


# --------------------------------------------------------------------------- #
# comparisons and summaries
# --------------------------------------------------------------------------- #
SUMMARY_METRICS = ["macro_f1", "balanced_accuracy", "accuracy", "ece", "aurc",
                   "acc_at_cov90", "acc_at_cov80", "ood_auroc", "train_time_s"]


def summarise(rows: List[Dict], io, table: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    cols = [c for c in SUMMARY_METRICS if c in df.columns]
    s = df.groupby("label")[cols].agg(["mean", "std", "count"]).round(4)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    s.to_csv(io.path("tables", f"{table}.csv"), index=False)
    return s


def compare_arms(rows: List[Dict], pairs: Sequence[tuple], io, name: str,
                 metric: str = "macro_f1") -> pd.DataFrame:
    """Seed-paired comparison for each (label_a, label_b): mean difference a - b, bootstrap
    CI, Wilcoxon / t p-values and Holm correction across the pairs."""
    from src.statistics.tests import holm_bonferroni, paired_comparison
    df = pd.DataFrame(rows)
    out = []
    for a, b in pairs:
        A = df[df["label"] == a].set_index("seed")[metric].dropna()
        B = df[df["label"] == b].set_index("seed")[metric].dropna()
        shared = sorted(set(A.index) & set(B.index))
        if len(shared) < 2:
            out.append({"a": a, "b": b, "n_seeds": len(shared), "note": "fewer than 2 shared seeds"})
            continue
        c = paired_comparison(A.loc[shared].values, B.loc[shared].values, a, b, seed=0)
        out.append({"a": a, "b": b, "n_seeds": len(shared), "mean_a": float(A.loc[shared].mean()),
                    "mean_b": float(B.loc[shared].mean()),
                    "mean_difference": c["mean_difference"], "ci95_low": c["ci95_low"],
                    "ci95_high": c["ci95_high"], "p": c["preferred_p"],
                    "test": c.get("preferred_test"), "cohens_dz": c["cohens_dz"],
                    "power_warning": c.get("power_warning")})
    tested = [i for i, r in enumerate(out) if r.get("p") is not None]
    if tested:
        corr = holm_bonferroni([out[i]["p"] for i in tested], 0.05)
        for j, i in enumerate(tested):
            out[i]["holm_p"] = float(corr["adjusted_p"][j])
            out[i]["significant_holm"] = bool(corr["reject"][j])
    res = pd.DataFrame(out)
    res.to_csv(io.path("tables", f"{name}.csv"), index=False)
    return res


def intra_vs_inter(rows_intra: List[Dict], rows_ds: List[Dict], io) -> pd.DataFrame:
    """Same architecture, four-class macro-F1 (N,S,V,F): intra-patient Kaggle test (from
    the saved predictions, Q beats removed and a Q prediction counted as an error) vs
    inter-patient DS2."""
    from sklearn.metrics import f1_score
    rec = []
    for r in rows_intra:
        if r.get("variant") or r["model"] == "SVM":
            continue
        p = io.path("predictions", f"{r['experiment_id']}_test.npz")
        if not p.exists():
            continue
        z = np.load(p)
        k = z["y_true"] < 4
        rec.append({"model": r["model"], "label": str(r.get("label") or r["model"]),
                    "seed": r["seed"], "protocol": "intra-patient (Kaggle)",
                    "macro_f1_NSVF": float(f1_score(z["y_true"][k], z["y_pred"][k],
                                                    labels=[0, 1, 2, 3], average="macro",
                                                    zero_division=0))})
    for r in rows_ds:
        rec.append({"model": r["model"], "label": str(r.get("label") or r["model"]),
                    "seed": r["seed"], "protocol": "inter-patient (DS1/DS2)",
                    "macro_f1_NSVF": r.get("macro_f1")})
    df = pd.DataFrame(rec)
    if df.empty:
        return df
    # one row per training arm: two Kachuee DS1/DS2 arms (shared vs published recipe)
    # must not be pooled into one mean.
    s = df.groupby(["model", "label", "protocol"])["macro_f1_NSVF"].agg(["mean", "std", "count"]).round(4)
    s = s.reset_index()
    s.to_csv(io.path("tables", "round2_intra_vs_inter_patient.csv"), index=False)
    return s


def ds12_per_class(rows_ds: List[Dict], io, table: str = "round2_ds12_per_class") -> pd.DataFrame:
    """AAMI-style per-class sensitivity and positive predictivity on DS2, mean +/- SD."""
    rec = []
    for r in rows_ds:
        res = io.load_json("logs", f"{r['experiment_id']}_result.json") or {}
        pc = (res.get("test_metrics") or {}).get("per_class") or {}
        row = {"label": r["label"], "seed": r["seed"]}
        for c in DS_CLASSES:
            if c in pc:
                row[f"Se_{c}"], row[f"PPV_{c}"] = pc[c]["recall"], pc[c]["precision"]
        row["macro_f1"], row["accuracy"] = r.get("macro_f1"), r.get("accuracy")
        rec.append(row)
    df = pd.DataFrame(rec)
    if df.empty:
        return df
    s = df.groupby("label").agg(["mean", "std"]).drop(columns="seed", level=0).round(4)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    s.to_csv(io.path("tables", f"{table}.csv"), index=False)
    return s
