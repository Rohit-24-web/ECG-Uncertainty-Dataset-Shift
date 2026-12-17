"""Training framework.

Guarantees enforced here (they are the difference between a result and a claim):
  * The validation set drives early stopping and best-model selection.
  * The test set is never passed to this class. `fit` accepts train and val only.
  * Mixed precision on CUDA, fp32 on CPU, identical maths otherwise.
  * Checkpoints allow an interrupted Kaggle session to resume.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ..evaluation.metrics import classification_metrics


def make_loader(X: np.ndarray, y: Optional[np.ndarray], batch_size: int,
                shuffle: bool = False, num_workers: int = 0,
                sampler=None, seed: int = 0) -> DataLoader:
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    if y is None:
        ds = TensorDataset(Xt)
    else:
        ds = TensorDataset(Xt, torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=(shuffle and sampler is None),
                      sampler=sampler, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False,
                      generator=g if shuffle else None)


def balanced_sampler(y: np.ndarray, num_classes: int, seed: int = 0) -> WeightedRandomSampler:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = (1.0 / counts)[y]
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                 num_samples=len(y), replacement=True, generator=g)


class FocalLoss(nn.Module):
    """Focal loss (Lin et al. 2017): cross-entropy scaled by (1 - p_t)^gamma, so easy,
    abundant beats (mostly N) contribute less and rare classes more. `weight` is the same
    per-class weight the cross-entropy uses."""

    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits.float(), dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            w = self.weight[target]
            return (loss * w).sum() / w.sum()
        return loss.mean()


class Trainer:
    def __init__(self, model: nn.Module, cfg, device: torch.device,
                 class_weights: Optional[np.ndarray] = None,
                 checkpoint_path: Optional[str | Path] = None,
                 log_path: Optional[str | Path] = None,
                 verbose: bool = True):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.verbose = verbose
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.log_path = Path(log_path) if log_path else None

        t = cfg.training
        w = (torch.as_tensor(class_weights, dtype=torch.float32, device=device)
             if class_weights is not None else None)
        if t.get("loss", "ce") == "focal":
            self.criterion = FocalLoss(weight=w, gamma=float(t.get("focal_gamma", 2.0)))
        else:
            self.criterion = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.Adam if t.get("optimizer", "adamw") == "adam" else torch.optim.AdamW
        self.optimizer = opt(model.parameters(), lr=t.learning_rate,
                             weight_decay=t.weight_decay)
        if t.get("scheduler", "cosine") == "step":
            # Used to reproduce a published optimiser schedule (Kachuee et al. 2018:
            # Adam, lr x0.75 every 10,000 iterations, expressed here in epochs).
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=int(t.get("step_size_epochs", 20)),
                gamma=float(t.get("step_gamma", 0.75)))
        else:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=t.epochs)
        self.use_amp = bool(t.amp) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.history: List[Dict] = []
        self.best_score = -np.inf
        self.best_epoch = -1
        self.start_epoch = 0

    # ------------------------------------------------------------------ #
    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        if self.checkpoint_path is None:
            return
        state = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "history": self.history,
        }
        torch.save(state, self.checkpoint_path)
        if is_best:
            torch.save({"model_state": self.model.state_dict(),
                        "epoch": epoch, "score": self.best_score},
                       self.checkpoint_path.with_suffix(".best.pt"))

    def maybe_resume(self) -> bool:
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            return False
        best = self.checkpoint_path.with_suffix(".best.pt")
        if not best.exists():
            # The last-epoch state is useless without the best-epoch weights that
            # model selection points at; resuming would silently evaluate the wrong
            # epoch. Train this run from scratch instead.
            if self.verbose:
                print("  last checkpoint found but best-epoch weights missing - "
                      "training from scratch")
            return False
        ck = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model_state"])
        self.optimizer.load_state_dict(ck["optimizer_state"])
        self.scheduler.load_state_dict(ck["scheduler_state"])
        self.scaler.load_state_dict(ck["scaler_state"])
        self.best_score = ck["best_score"]
        self.best_epoch = ck["best_epoch"]
        self.history = ck["history"]
        self.start_epoch = ck["epoch"] + 1
        if self.verbose:
            print(f"  resumed from epoch {self.start_epoch}")
        return True

    def load_best(self) -> None:
        if self.checkpoint_path is None:
            return
        best = self.checkpoint_path.with_suffix(".best.pt")
        if best.exists():
            ck = torch.load(best, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model_state"])

    # ------------------------------------------------------------------ #
    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            xb = xb.to(self.device, non_blocking=True)
            yb = yb.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                loss = self.criterion(self.model(xb), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss - check inputs/LR.")
            self.scaler.scale(loss).backward()
            if self.cfg.training.grad_clip:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        return total / max(n, 1)

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> Tuple[float, Dict]:
        self.model.eval()
        total, n = 0.0, 0
        logits_all, y_all = [], []
        for xb, yb in loader:
            xb = xb.to(self.device, non_blocking=True)
            yb = yb.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
            total += float(loss.item()) * xb.size(0)
            n += xb.size(0)
            logits_all.append(logits.float().cpu())
            y_all.append(yb.cpu())
        logits = torch.cat(logits_all).numpy()
        y = torch.cat(y_all).numpy()
        m = classification_metrics(y, logits.argmax(1), self.cfg.data.num_classes)
        return total / max(n, 1), m

    # ------------------------------------------------------------------ #
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray, seed: int = 0,
            epochs: Optional[int] = None) -> Dict:
        t = self.cfg.training
        epochs = epochs or t.epochs
        sampler = (balanced_sampler(y_train, self.cfg.data.num_classes, seed)
                   if t.imbalance == "balanced_sampler" else None)
        train_dl = make_loader(X_train, y_train, t.batch_size, shuffle=True,
                               num_workers=t.num_workers, sampler=sampler, seed=seed)
        val_dl = make_loader(X_val, y_val, t.eval_batch_size,
                             num_workers=t.num_workers, seed=seed)

        monitor = t.monitor.replace("val_", "")
        bad, t0 = 0, time.time()
        for epoch in range(self.start_epoch, epochs):
            tr_loss = self._train_epoch(train_dl)
            va_loss, va_metrics = self._eval_epoch(val_dl)
            self.scheduler.step()
            score = va_metrics[monitor]

            rec = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                   "lr": self.optimizer.param_groups[0]["lr"], **{f"val_{k}": v
                   for k, v in va_metrics.items() if not isinstance(v, (list, dict))}}
            self.history.append(rec)
            if self.verbose:
                print(f"  ep {epoch:03d}  train {tr_loss:.4f}  val {va_loss:.4f}  "
                      f"val_{monitor} {score:.4f}")

            is_best = score > self.best_score
            if is_best:
                self.best_score, self.best_epoch, bad = score, epoch, 0
            else:
                bad += 1
            self._save_checkpoint(epoch, is_best)
            if bad >= t.patience:
                if self.verbose:
                    print(f"  early stop at epoch {epoch} (best {self.best_epoch})")
                break

        self.load_best()
        out = {"best_epoch": self.best_epoch, f"best_val_{monitor}": self.best_score,
               "epochs_run": len(self.history), "train_time_s": round(time.time() - t0, 2),
               "history": self.history}
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w") as f:
                json.dump(out, f, indent=2)
        return out


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, device: torch.device,
                   batch_size: int = 512) -> np.ndarray:
    """Batched deterministic inference. Never puts the full dataset on the GPU."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size],
                                                   dtype=np.float32)).to(device)
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()
