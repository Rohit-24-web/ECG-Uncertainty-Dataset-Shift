"""Train and evaluate one (arm, split, seed). Resumable, never retrains a finished run.

Outputs under the revision root:
  checkpoints/<run_id>.best.pt
  logs/<run_id>_train.json, logs/<run_id>_result.json
  predictions/<run_id>_<eval_set>.npz   (beat-level: y_true, y_pred, probs, MC entropy,
                                          MI, record id)  - the prediction-level outputs
                                          Reviewer 1 (comment 7) asks to release.
Headline predictions are single-pass softmax (as in the manuscript); MC dropout (20
passes) gives the uncertainty scores.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from src.data.mitbih import class_weights
from src.training.trainer import Trainer, predict_logits
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.utils import set_seed

from .models import CtxRRNet


def run_id(experiment: str, arm: str, split: str, seed: int) -> str:
    h = hashlib.sha1(f"{experiment}|{arm}|{split}|{seed}".encode()).hexdigest()[:8]
    return f"r1_{experiment}_{arm}_{split}_s{seed}_{h}".replace("/", "-")


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def build(arm: Dict, cfg):
    return CtxRRNet(arm["n_ch"], arm["n_rr"], num_classes=int(cfg.data.num_classes),
                    length=int(cfg.representation.input_length),
                    channels=tuple(cfg.model.channels), dropout=float(cfg.model.dropout))


def train_eval(root: Path, experiment: str, arm: Dict, split_name: str, seed: int, cfg,
               device, train, val, evals: Dict, deadline: Optional[float] = None,
               verbose: bool = True) -> Optional[Dict]:
    """train/val: (X, y, rec). evals: {name: (X, y, rec)}. Returns the result dict, or
    None if the deadline stops it before it starts (finished work is never lost)."""
    root = Path(root)
    rid = run_id(experiment, arm["name"], split_name, seed)
    res_f = root / "logs" / f"{rid}_result.json"
    if res_f.exists():
        res = json.loads(res_f.read_text())
        if set(evals) <= set(res.get("evals", {})):
            return res
    for d in ("checkpoints", "logs", "predictions"):
        (root / d).mkdir(parents=True, exist_ok=True)
    ck = root / "checkpoints" / f"{rid}.pt"
    best = ck.with_suffix(".best.pt")
    log = root / "logs" / f"{rid}_train.json"
    if not (log.exists() and best.exists()):
        if deadline is not None and time.time() > deadline:
            return None
        set_seed(seed, cfg.experiment.deterministic)
        model = build(arm, cfg)
        nc = int(cfg.data.num_classes)
        cw = class_weights(train[1], nc, power=cfg.training.get("class_weight_power", 1.0)) \
            if cfg.training.imbalance == "class_weight" else None
        tr = Trainer(model, cfg, device, class_weights=cw, checkpoint_path=ck, log_path=log,
                     verbose=False)
        tr.maybe_resume()
        tr.fit(train[0], train[1], val[0], val[1], seed=seed)
    model = build(arm, cfg).to(device)
    state = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()
    train_log = json.loads(log.read_text())
    bs = int(cfg.training.eval_batch_size)
    out = {"run_id": rid, "experiment": experiment, "arm": arm["name"], "split": split_name,
           "seed": seed, "feature_set": arm["feature_set"], "pipeline": arm.get("pipeline", "default"),
           "best_val_macro_f1": train_log.get("best_val_macro_f1"),
           "best_epoch": train_log.get("best_epoch"), "evals": {}}
    for name, (X, y, rec) in evals.items():
        if len(y) == 0:
            continue
        probs = _softmax(predict_logits(model, X, device, bs))
        mc = mc_dropout_predict(model, X, device, int(cfg.uncertainty.mc_samples), bs)
        pred = probs.argmax(1)
        np.savez_compressed(root / "predictions" / f"{rid}_{name}.npz", y_true=y, y_pred=pred,
                            probs=probs.astype(np.float32),
                            mc_entropy=mc["predictive_entropy"].astype(np.float32),
                            mc_mi=mc["mutual_information"].astype(np.float32),
                            record=rec.astype(str))
        out["evals"][name] = summarise_predictions(y, pred, probs, mc["predictive_entropy"])
    res_f.write_text(json.dumps(out, indent=2, default=float))
    if verbose:
        msg = "  ".join(f"{k} F1 {v['macro_f1']:.3f}" for k, v in out["evals"].items())
        print(f"  {rid}: {msg}")
    return out


def summarise_predictions(y, pred, probs, unc) -> Dict:
    from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
    labels = [0, 1, 2, 3]
    p, r, _, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    correct = pred == y
    d = {"n": int(len(y)), "macro_f1": float(f1_score(y, pred, labels=labels, average="macro",
                                                       zero_division=0)),
         "accuracy": float(correct.mean())}
    for i, c in enumerate("NSVF"):
        d[f"Se_{c}"], d[f"PPV_{c}"], d[f"n_{c}"] = float(r[i]), float(p[i]), int(s[i])
    d["error_detection_auroc"] = (float(roc_auc_score(~correct, unc))
                                  if 0 < correct.sum() < len(correct) else None)
    order = np.argsort(unc)
    k = int(round(0.9 * len(y)))
    d["acc_at_cov90"] = float(correct[order[:k]].mean()) if k else None
    return d
