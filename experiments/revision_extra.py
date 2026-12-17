"""Sections 29-30: two reviewer requests that need no retraining.

29  Train / validation / test performance of every trained checkpoint, so overfitting can
    be judged from numbers rather than from loss curves (Reviewer 4).
30  "Familiarity" analysis: is the MIT-BIH test set closer to the training data than an
    external set is? The manuscript argued that the intra-patient test split is more
    familiar to the model, which makes external data easier to tell apart (Reviewer 3,
    point 4). This measures it directly with nearest-neighbour distances to the training
    set, in raw input space (model-free) and in each architecture's feature space.

Both are inference only and write their tables incrementally.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import classification_metrics
from src.models.architectures import build_model
from src.training.trainer import predict_logits
from src.uncertainty.shift_detectors import extract_features
from src.uncertainty.stratified_auroc import pairwise_auroc


def _main_rows(rows) -> List[Dict]:
    return [r for r in rows if not r.get("variant") and r.get("model") != "SVM"
            and r.get("experiment_id")]


def _load(exp_id: str, model_name: str, cfg, io, device):
    m = build_model(model_name, cfg).to(device)
    ck = torch.load(io.checkpoint_path(exp_id).with_suffix(".best.pt"), map_location=device,
                    weights_only=False)
    m.load_state_dict(ck.get("model_state", ck))
    return m.eval()


# --------------------------------------------------------------------------- #
# 29. train / val / test
# --------------------------------------------------------------------------- #
def train_val_test_table(rows, data, cfg, io, device, verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Deterministic macro-F1 / balanced accuracy / accuracy on all three splits.

    Writes revision_train_val_test_runs.csv (one row per checkpoint, flushed after each)
    and revision_train_val_test_summary.csv (mean and SD per architecture).
    """
    nc = len(cfg.data.class_names)
    bs = cfg.training.eval_batch_size
    out: List[Dict] = []
    runs_path = io.path("tables", "revision_train_val_test_runs.csv")
    for r in _main_rows(rows):
        try:
            m = _load(r["experiment_id"], r["model"], cfg, io, device)
        except FileNotFoundError:
            if verbose:
                print(f"  no checkpoint for {r['experiment_id']} - skipped")
            continue
        rec = {"model": r["model"], "seed": r["seed"], "experiment_id": r["experiment_id"]}
        with torch.no_grad():
            for split in ("train", "val", "test"):
                X, y = getattr(data, f"X_{split}"), getattr(data, f"y_{split}")
                pred = predict_logits(m, X, device, bs).argmax(1)
                met = classification_metrics(y, pred, num_classes=nc)
                rec[f"{split}_macro_f1"] = float(met["macro_f1"])
                rec[f"{split}_balanced_accuracy"] = float(met["balanced_accuracy"])
                rec[f"{split}_accuracy"] = float(met["accuracy"])
        rec["gap_train_minus_test_macro_f1"] = rec["train_macro_f1"] - rec["test_macro_f1"]
        out.append(rec)
        pd.DataFrame(out).to_csv(runs_path, index=False)
        if verbose:
            print(f"  {r['experiment_id']:<34} train {rec['train_macro_f1']:.4f}  "
                  f"val {rec['val_macro_f1']:.4f}  test {rec['test_macro_f1']:.4f}")
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    runs = pd.DataFrame(out)
    if runs.empty:
        return {"runs": runs, "summary": runs}
    cols = [c for c in runs.columns if c.endswith(("macro_f1", "balanced_accuracy", "accuracy"))]
    summ = runs.groupby("model")[cols].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(io.path("tables", "revision_train_val_test_summary.csv"), index=False)
    return {"runs": runs, "summary": summ}


# --------------------------------------------------------------------------- #
# 30. familiarity
# --------------------------------------------------------------------------- #
def nn_distance(query: np.ndarray, ref: np.ndarray, device, chunk: int = 1024,
                exclude_self: bool = False) -> np.ndarray:
    """Euclidean distance from each query row to its nearest row of `ref`.

    Brute force in chunks on the GPU (or CPU). With exclude_self the query must be a
    subset of ref given by identical row order prefix - used for train->train
    leave-one-out, where the zero self-distance is skipped by taking the 2nd nearest.
    """
    R = torch.from_numpy(np.ascontiguousarray(ref, dtype=np.float32)).to(device)
    r2 = (R * R).sum(1)
    out = []
    k = 2 if exclude_self else 1
    for i in range(0, len(query), chunk):
        Q = torch.from_numpy(np.ascontiguousarray(query[i:i + chunk], dtype=np.float32)).to(device)
        d2 = (Q * Q).sum(1, keepdim=True) + r2[None, :] - 2.0 * Q @ R.T
        d2.clamp_(min=0)
        vals = torch.topk(d2, k, dim=1, largest=False).values[:, k - 1]
        out.append(vals.sqrt().cpu())
    return torch.cat(out).numpy()


def _distance_block(space: str, model: str, tr, va, te, ext, device, rng,
                    n_train_probe: int) -> List[Dict]:
    probe = rng.choice(len(tr), size=min(n_train_probe, len(tr)), replace=False)
    # train -> train, leave-one-out: the probes are moved to the front of the reference
    # so exclude_self can drop the zero distance to themselves.
    order = np.concatenate([probe, np.setdiff1d(np.arange(len(tr)), probe)])
    d_tr = nn_distance(tr[probe], tr[order], device, exclude_self=True)
    d = {"train (leave-one-out)": d_tr,
         "validation": nn_distance(va, tr, device),
         "MIT-BIH test": nn_distance(te, tr, device)}
    if ext is not None:
        d["PTB-XL (external)"] = nn_distance(ext, tr, device)
    thr = float(np.median(d_tr))
    rows = []
    for name, v in d.items():
        rows.append({"space": space, "model": model, "set": name, "n": int(len(v)),
                     "median_nn_distance": float(np.median(v)),
                     "mean_nn_distance": float(np.mean(v)),
                     "p90_nn_distance": float(np.percentile(v, 90)),
                     "frac_closer_than_typical_train_neighbour": float((v <= thr).mean()),
                     "auroc_vs_test": (float(pairwise_auroc(d["MIT-BIH test"], v))
                                       if name != "MIT-BIH test" else None)})
    return rows


def familiarity_analysis(rows, data, X_ood: Optional[np.ndarray], cfg, io, device,
                         n_train_probe: int = 5000, seed: int = 0,
                         verbose: bool = True) -> pd.DataFrame:
    """Nearest-neighbour distance to the training set for val, test and external beats.

    Interpretation: if MIT-BIH test beats sit as close to the training set as training
    beats sit to each other (and as validation beats do), the intra-patient test split is
    'familiar'. auroc_vs_test > 0.5 for the external set means external beats are
    farther from the training data than test beats are - i.e. distance alone separates
    them. Reported in raw input space (no model) and in each architecture's feature space
    (seed-0 checkpoint of each architecture).
    """
    rng = np.random.default_rng(seed)
    out: List[Dict] = []
    path = io.path("tables", "revision_familiarity_nn_distance.csv")

    out += _distance_block("raw input", "-", data.X_train.reshape(len(data.X_train), -1),
                           data.X_val.reshape(len(data.X_val), -1),
                           data.X_test.reshape(len(data.X_test), -1),
                           None if X_ood is None else X_ood.reshape(len(X_ood), -1),
                           device, rng, n_train_probe)
    pd.DataFrame(out).to_csv(path, index=False)
    if verbose:
        print("  raw input space done")

    first_seed: Dict[str, Dict] = {}
    for r in _main_rows(rows):
        if r["model"] not in first_seed or r["seed"] < first_seed[r["model"]]["seed"]:
            first_seed[r["model"]] = r
    for model_name, r in sorted(first_seed.items()):
        try:
            m = _load(r["experiment_id"], model_name, cfg, io, device)
        except FileNotFoundError:
            continue
        with torch.no_grad():
            f = {k: extract_features(m, X, device)["features"]
                 for k, X in (("tr", data.X_train), ("va", data.X_val), ("te", data.X_test))}
            fe = None if X_ood is None else extract_features(m, X_ood, device)["features"]
        out += _distance_block("penultimate features", model_name, f["tr"], f["va"], f["te"],
                               fe, device, rng, n_train_probe)
        pd.DataFrame(out).to_csv(path, index=False)
        if verbose:
            print(f"  feature space done: {model_name} ({r['experiment_id']})")
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return pd.DataFrame(out)
