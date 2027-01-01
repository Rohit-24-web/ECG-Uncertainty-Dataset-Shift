"""Training and evaluation of one R2 model, resumable and fingerprinted.

A run is identified by the SHA-256 fingerprint of everything that determines the trained
weights: arm (feature set, pipeline), training and validation (database, record[, segment])
lists, training configuration, seed, scaler rule, R2 training-code version and the R1
snapshot manifest. Run folder: <out>/runs/<run_id>/ with fingerprint.json, checkpoint.pt
(every epoch, atomic), checkpoint.best.pt, train_log.json, scaler.json, result.json.
Predictions: <out>/predictions/<run_id>__<eval>.npz with beat identities.

  * A finished run is never retrained (resume without duplicate training).
  * An interrupted run resumes from its last epoch checkpoint.
  * A fingerprint collision with different content is refused.
  * R1 checkpoints are never written to; reuse of an R1 model goes through reuse_r1_model(),
    which checks that its arm, split and configuration match.
Training uses R1's Trainer (same optimiser, schedule, class weights, AMP on CUDA, early
stopping on validation macro-F1) and R1's CtxRRNet.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from .config import training_signature
from .features import Bundle, TrainOnlyScaler, shuffle_rr
from .integrity import IntegrityError, assert_finite, assert_probabilities, assert_unique_ids
from .io import atomic_savez, atomic_torch_save, atomic_write_json, fingerprint, sha256_file
from .metrics import confusion, ece, summary_from_confusion, uncertainty_metrics
from .r1_resolver import MANIFEST, ensure_snapshot_on_path

ensure_snapshot_on_path()

TRAIN_CODE_VERSION = "r2-train-1"


class FingerprintMismatch(RuntimeError):
    pass


class GracefulStop(Exception):
    """Raised after a checkpoint was saved when a stop was requested."""


class DeadlineReached(Exception):
    pass


def arm_spec(name: str) -> Dict:
    from .beats import Pipeline
    from .constants import ARMS
    from .features import FEATURE_SETS, LATENCY, N_RR
    fs, over = ARMS[name]
    chans, rr_kind, causal = FEATURE_SETS[fs]
    pipe = Pipeline(**over)
    return {"name": name, "feature_set": fs, "pipe": pipe, "pipeline": pipe.describe(),
            "n_ch": len(chans), "n_rr": N_RR[rr_kind], "causal": causal, "latency": LATENCY[fs]}


def snapshot_hash() -> str:
    return sha256_file(MANIFEST) if MANIFEST.exists() else "no-manifest"


def run_fingerprint(arm: Dict, train_desc, val_desc, cfg, seed: int, extra: Optional[Dict] = None) -> Dict:
    return {"code": TRAIN_CODE_VERSION, "r1_snapshot": snapshot_hash(),
            "arm": {k: arm[k] for k in ("name", "feature_set", "pipeline", "n_ch", "n_rr")},
            "train": train_desc, "val": val_desc, "training": training_signature(cfg),
            "seed": int(seed), "scaler": "train-only z-score of RR columns (R1 Standardiser)",
            "extra": extra or {}}


def run_id_of(arm_name: str, fp_desc: Dict) -> str:
    return f"r2_{arm_name}_s{fp_desc['seed']}_{fingerprint(fp_desc)[:12]}"


def build_model(arm: Dict, cfg):
    from revision_r1.train import build
    return build(arm, cfg)


def eval_batch_size(device) -> int:
    try:
        import torch
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info()
            return 4096 if free > 3e9 else (2048 if free > 1.5e9 else 512)
    except Exception:  # noqa: BLE001
        pass
    return 1024


def _make_trainer(model, cfg, device, cw, ck: Path, log: Path, stop_check: Optional[Callable]):
    from src.training.trainer import Trainer

    class R2Trainer(Trainer):
        def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
            state = {"epoch": epoch, "model_state": self.model.state_dict(),
                     "optimizer_state": self.optimizer.state_dict(),
                     "scheduler_state": self.scheduler.state_dict(),
                     "scaler_state": self.scaler.state_dict(), "best_score": self.best_score,
                     "best_epoch": self.best_epoch, "history": self.history}
            if is_best:
                atomic_torch_save({"model_state": self.model.state_dict(), "epoch": epoch,
                                   "score": self.best_score}, self.checkpoint_path.with_suffix(".best.pt"))
            atomic_torch_save(state, self.checkpoint_path)
            if stop_check is not None and stop_check():
                raise GracefulStop(f"stop requested after epoch {epoch}")

    return R2Trainer(model, cfg, device, class_weights=cw, checkpoint_path=ck, log_path=log,
                     verbose=False)


def _fit(arm, cfg, device, train: Bundle, val: Bundle, seed: int, run_dir: Path,
         stop_check, meta: Dict) -> None:
    import torch
    from src.data.mitbih import class_weights
    from src.utils import set_seed
    ck, log = run_dir / "checkpoint.pt", run_dir / "train_log.json"
    c = cfg
    for attempt in range(4):
        try:
            set_seed(seed, c.experiment.deterministic)
            model = build_model(arm, c)
            nc = int(c.data.num_classes)
            cw = class_weights(train.y, nc, power=c.training.get("class_weight_power", 1.0)) \
                if c.training.imbalance == "class_weight" else None
            tr = _make_trainer(model, c, device, cw, ck, log, stop_check)
            meta["resumed_from_epoch"] = tr.start_epoch if tr.maybe_resume() else None
            meta["n_training_sessions"] = meta.get("n_training_sessions", 0) + 1
            tr.fit(train.X, train.y, val.X, val.y, seed=seed)
            meta["batch_size_effective"] = int(c.training.batch_size)
            return
        except getattr(torch.cuda, "OutOfMemoryError", RuntimeError) as exc:
            if "out of memory" not in str(exc).lower() or attempt == 3:
                raise
            torch.cuda.empty_cache()
            c = copy.deepcopy(c)
            c.training.batch_size = max(16, int(c.training.batch_size) // 2)
            meta.setdefault("deviations", []).append(
                f"CUDA OOM: batch size reduced to {c.training.batch_size} (REQUIRES_MANUAL_REVIEW)")


def predict(model, X: np.ndarray, device, cfg) -> Dict[str, np.ndarray]:
    from src.training.trainer import predict_logits
    from src.uncertainty.mc_dropout import mc_dropout_predict
    from .detectors import softmax_rows
    bs = eval_batch_size(device)
    logits = predict_logits(model, X, device, bs)
    probs = softmax_rows(logits)
    assert_probabilities(probs, "single-pass softmax")
    mc = mc_dropout_predict(model, X, device, int(cfg.uncertainty.mc_samples), bs)
    assert_probabilities(mc["mean_probs"], "MC mean probabilities", atol=1e-3)
    return {"logits": logits.astype(np.float32), "probs": probs.astype(np.float32),
            "pred": probs.argmax(1).astype(np.int64),
            "mc_entropy": mc["predictive_entropy"].astype(np.float32),
            "mc_mi": mc["mutual_information"].astype(np.float32)}


def eval_fingerprint(b: Bundle) -> str:
    return fingerprint({"ids": b.beat_id.tolist(), "y": b.y.tolist(),
                        "xsum": float(np.round(b.X.astype(np.float64).sum(), 3))})


def save_predictions(path: Path, b: Bundle, p: Dict, run_id: str, eval_name: str, efp: str) -> None:
    assert_unique_ids(b.beat_id, f"{run_id}/{eval_name}")
    atomic_savez(path, beat_id=b.beat_id, record=b.record, patient=b.patient, db=b.db,
                 y_true=b.y, y_pred=p["pred"], probs=p["probs"], logits=p["logits"],
                 mc_entropy=p["mc_entropy"], mc_mi=p["mc_mi"], run_id=np.array(run_id),
                 eval_name=np.array(eval_name), eval_fingerprint=np.array(efp),
                 class_order=np.array(["N", "S", "V", "F"]))


def load_predictions(path: Path) -> Dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["y"], d["pred"] = d["y_true"], d["y_pred"]
    return d


def prepare(arm: Dict, train: Bundle, val: Bundle, evals: Dict[str, Bundle], seed: int,
            n_wave: int):
    """Train-only scaling (and the shuffled-RR control) exactly as R1's prepared()."""
    import zlib
    sc = TrainOnlyScaler(n_wave, arm["n_rr"]).fit(train)

    def fin(b: Bundle, salt: int) -> Bundle:
        X = sc.transform(b.X)
        if arm["feature_set"] == "rr_causal_shuffled":
            X = shuffle_rr(X, n_wave, seed * 1000 + salt)
        return Bundle(X, b.y, b.beat_id, b.record, b.patient, b.db)

    ev = {k: fin(v, zlib.crc32(k.encode()) % 997) for k, v in evals.items()}
    return fin(train, 1), fin(val, 2), ev, sc


def train_eval(out_root: Path, arm: Dict, train: Bundle, val: Bundle, evals: Dict[str, Bundle],
               seed: int, cfg, device, train_desc, val_desc, experiments: List[str],
               extra: Optional[Dict] = None, stop_check: Optional[Callable] = None,
               deadline: Optional[float] = None, split_name: str = "") -> Dict:
    """Train (or resume / reuse) one model and evaluate it on every eval set."""
    out_root = Path(out_root)
    fp_desc = run_fingerprint(arm, train_desc, val_desc, cfg, seed, extra)
    rid = run_id_of(arm["name"], fp_desc)
    run_dir = out_root / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    fp_file = run_dir / "fingerprint.json"
    full_fp = fingerprint(fp_desc)
    if fp_file.exists():
        old = json.loads(fp_file.read_text())
        if old.get("sha256") != full_fp:
            raise FingerprintMismatch(f"{rid}: stored fingerprint differs; refusing to reuse")
    else:
        atomic_write_json(fp_file, {"sha256": full_fp, "description": fp_desc})
    meta_f = run_dir / "meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {"run_id": rid}
    meta["experiments"] = sorted(set(meta.get("experiments", [])) | set(experiments))
    meta["splits"] = sorted(set(meta.get("splits", [])) | ({split_name} if split_name else set()))
    if len(train) == 0 or len(val) == 0:
        raise IntegrityError(f"{rid}: empty training or validation set")
    for b, nm in ((train, "train"), (val, "val")):
        assert_finite(b.X, f"{rid} {nm} inputs")
    # no beat, record or patient may be in two of train / val / any eval set
    tr_p, va_p = set(train.patient.tolist()), set(val.patient.tolist())
    if tr_p & va_p:
        raise IntegrityError(f"{rid}: train/val share patients {sorted(tr_p & va_p)[:5]}")
    for k, e in evals.items():
        if not k.startswith("familiar") and (set(e.patient.tolist()) & (tr_p | va_p)):
            raise IntegrityError(f"{rid}: eval set {k} shares patients with training/validation")
    n_wave = arm["n_ch"] * int(cfg.representation.input_length)
    tr, va, ev, sc = prepare(arm, train, val, evals, seed, n_wave)
    atomic_write_json(run_dir / "scaler.json", sc.to_dict())
    best = run_dir / "checkpoint.best.pt"
    log = run_dir / "train_log.json"
    if not (best.exists() and log.exists()):
        if deadline is not None and time.time() > deadline:
            raise DeadlineReached(rid)
        t0 = time.time()
        try:
            _fit(arm, cfg, device, tr, va, seed, run_dir, stop_check, meta)
        finally:                       # an interrupted session is recorded too
            meta["train_seconds"] = meta.get("train_seconds", 0) + round(time.time() - t0, 2)
            atomic_write_json(meta_f, meta)
    import torch
    model = build_model(arm, cfg).to(device)
    state = torch.load(best, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.eval()
    tlog = json.loads(log.read_text())
    res_f = run_dir / "result.json"
    result = json.loads(res_f.read_text()) if res_f.exists() else {"evals": {}}
    result.update({"run_id": rid, "arm": arm["name"], "seed": int(seed),
                   "feature_set": arm["feature_set"], "pipeline": arm["pipeline"],
                   "best_epoch": tlog.get("best_epoch"),
                   "best_val_macro_f1": tlog.get("best_val_macro_f1"),
                   "epochs_run": tlog.get("epochs_run"), "experiments": meta["experiments"],
                   "splits": meta["splits"],
                   "n_train": int(len(train)), "n_val": int(len(val)),
                   "train_records": sorted(set(train.record.tolist())),
                   "val_records": sorted(set(val.record.tolist())),
                   "scaler_fit_records": sc.fit_records})
    pdir = out_root / "predictions"
    for name, b in ev.items():
        if len(b) == 0:
            continue
        efp = eval_fingerprint(evals[name])
        pf = pdir / f"{rid}__{name}.npz"
        if pf.exists() and result["evals"].get(name, {}).get("eval_fingerprint") == efp:
            continue
        p = predict(model, b.X, device, cfg)
        save_predictions(pf, evals[name], p, rid, name, efp)
        C = confusion(b.y, p["pred"])
        summ = summary_from_confusion(C)
        summ.update(uncertainty_metrics(p["probs"], b.y, p["mc_entropy"]))
        summ["ece"] = ece(p["probs"], b.y)
        summ["eval_fingerprint"] = efp
        summ["n_records"] = int(len(set(b.record.tolist())))
        summ["n_patients"] = int(len(set(b.patient.tolist())))
        result["evals"][name] = summ
    atomic_write_json(res_f, result)
    atomic_write_json(meta_f, meta)
    return result


def load_model(out_root: Path, run_id: str, arm: Dict, cfg, device):
    import torch
    model = build_model(arm, cfg).to(device)
    st = torch.load(Path(out_root) / "runs" / run_id / "checkpoint.best.pt", map_location=device,
                    weights_only=False)
    model.load_state_dict(st["model_state"])
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# R1 checkpoints (read only)
# --------------------------------------------------------------------------- #
def r1_run_id(experiment: str, arm: str, split: str, seed: int) -> str:
    """R1's run-id formula (revision_r1/train.py)."""
    import hashlib
    h = hashlib.sha1(f"{experiment}|{arm}|{split}|{seed}".encode()).hexdigest()[:8]
    return f"r1_{experiment}_{arm}_{split}_s{seed}_{h}".replace("/", "-")


def reuse_r1_model(r1_root: Path, experiment: str, arm: Dict, split: str, seed: int, cfg, device):
    """Load an R1 best checkpoint read-only after checking it fits this arm and config.
    Raises FileNotFoundError / FingerprintMismatch instead of substituting another model."""
    import torch
    rid = r1_run_id(experiment, arm["name"], split, seed)
    best = Path(r1_root) / "checkpoints" / f"{rid}.best.pt"
    if not best.exists():
        raise FileNotFoundError(f"R1 checkpoint missing: {best}")
    res = Path(r1_root) / "logs" / f"{rid}_result.json"
    if res.exists():
        r = json.loads(res.read_text())
        if r.get("feature_set") != arm["feature_set"] or r.get("arm") != arm["name"]:
            raise FingerprintMismatch(f"{rid}: R1 result describes {r.get('arm')}/"
                                      f"{r.get('feature_set')}")
    hp = Path(r1_root) / "hyperparameters.json"
    if hp.exists():
        h = json.loads(hp.read_text())
        for k, cur in (("dropout", float(cfg.model.dropout)),
                       ("batch_size", int(cfg.training.batch_size))):
            if k in h and float(h[k]) != float(cur):
                raise FingerprintMismatch(f"R1 {k}={h[k]} differs from the R2 config {cur}")
    model = build_model(arm, cfg).to(device)
    st = torch.load(best, map_location=device, weights_only=False)
    try:
        model.load_state_dict(st["model_state"])
    except RuntimeError as exc:
        raise FingerprintMismatch(f"{rid}: state dict does not fit {arm['name']}: {exc}") from exc
    model.eval()
    return model, rid
