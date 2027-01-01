"""Shared utilities: config loading, seeding, environment reporting, result IO."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
class Config(dict):
    """Dict with attribute access, nested.

    Nested dicts are converted to Config ONCE at construction. Converting lazily
    in __getattr__ returns a throwaway wrapper, so `cfg.training.epochs = 2`
    would silently write to a temporary and be lost - a bug that quietly ignores
    every runtime override.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in list(self.items()):
            if isinstance(v, dict) and not isinstance(v, Config):
                super().__setitem__(k, Config(v))

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def __setitem__(self, k, v):
        super().__setitem__(k, Config(v) if isinstance(v, dict)
                            and not isinstance(v, Config) else v)


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config not found at {path.resolve()}. "
            "Run from the ecg_project root or pass an explicit path."
        )
    with open(path) as f:
        return Config(yaml.safe_load(f))


def save_config(cfg: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_report(verbose: bool = True) -> Dict[str, Any]:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            if torch.cuda.is_available() else None
        ),
    }
    if verbose:
        print("=" * 62)
        print("ENVIRONMENT")
        print("=" * 62)
        for k, v in info.items():
            print(f"  {k:<16}: {v}")
        if not info["cuda_available"]:
            print("  NOTE: no GPU detected - running in CPU debug mode.")
        print("=" * 62)
    return info


# --------------------------------------------------------------------------- #
# Experiment identity + result IO
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentMeta:
    experiment_id: str
    model_name: str
    seed: int
    tag: str = ""
    hyperparams: Optional[dict] = None
    env: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


def make_experiment_id(model_name: str, seed: int, tag: str = "", extra: str = "") -> str:
    """Deterministic, collision-resistant, human-readable experiment id."""
    payload = f"{model_name}|{seed}|{tag}|{extra}"
    h = hashlib.sha1(payload.encode()).hexdigest()[:8]
    parts = [model_name, f"s{seed}"]
    if tag:
        parts.append(tag)
    parts.append(h)
    return "_".join(parts)


class ResultsIO:
    """Writes results under output_root/results/{tables,figures,predictions,logs,statistics}.

    Never overwrites across experiment ids: every filename carries the experiment id.
    """

    SUBDIRS = ("tables", "figures", "predictions", "logs", "statistics")

    def __init__(self, output_root: str | Path):
        self.root = Path(output_root)
        self.results = self.root / "results"
        self.checkpoints = self.root / "checkpoints"
        self.cache = self.root / "cache"
        for d in self.SUBDIRS:
            (self.results / d).mkdir(parents=True, exist_ok=True)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.cache.mkdir(parents=True, exist_ok=True)

    def path(self, kind: str, filename: str) -> Path:
        if kind not in self.SUBDIRS:
            raise ValueError(f"kind must be one of {self.SUBDIRS}, got {kind!r}")
        return self.results / kind / filename

    def save_json(self, obj: Any, kind: str, filename: str) -> Path:
        p = self.path(kind, filename)
        with open(p, "w") as f:
            json.dump(_jsonify(obj), f, indent=2)
        return p

    def load_json(self, kind: str, filename: str) -> Any:
        p = self.path(kind, filename)
        if not p.exists():
            return None
        with open(p) as f:
            return json.load(f)

    def save_csv(self, df, kind: str, filename: str) -> Path:
        p = self.path(kind, filename)
        df.to_csv(p, index=False)
        return p

    def save_npz(self, kind: str, filename: str, **arrays) -> Path:
        p = self.path(kind, filename)
        np.savez_compressed(p, **arrays)
        return p

    def checkpoint_path(self, experiment_id: str) -> Path:
        return self.checkpoints / f"{experiment_id}.pt"

    def has_result(self, experiment_id: str, require_checkpoint: bool = False) -> bool:
        """True only if the run is finished AND usable, so it is safe to skip.

        The result json must parse (a session killed mid-write leaves a truncated
        file). With require_checkpoint, the best-epoch weights must exist too: later
        sections reload them, so a result without weights is not a finished run.
        """
        p = self.path("logs", f"{experiment_id}_result.json")
        if not p.exists():
            return False
        try:
            with open(p) as f:
                if not json.load(f).get("experiment_id"):
                    return False
        except Exception:  # noqa: BLE001
            return False
        if require_checkpoint:
            best = self.checkpoint_path(experiment_id).with_suffix(".best.pt")
            if not (best.exists() and best.stat().st_size > 0):
                return False
        return True


def _jsonify(o: Any) -> Any:
    """Make an object JSON-safe.

    A manifest collects values from every stage of the pipeline, so it may legitimately
    contain pandas or numpy objects. Anything still unknown at the end is stringified
    rather than raising: losing the structure of one field is better than losing the
    whole manifest after a multi-hour run.
    """
    if isinstance(o, dict):
        return {str(k): _jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonify(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return _jsonify(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if o is None or isinstance(o, (str, int, bool)):
        return o
    # pandas, without importing it unless it is already loaded
    mod = type(o).__module__.split(".")[0]
    if mod == "pandas":
        if hasattr(o, "to_dict"):
            try:
                if getattr(o, "ndim", None) == 2:
                    return _jsonify(o.reset_index().to_dict("records"))
                return _jsonify(o.to_dict())
            except Exception:  # noqa: BLE001
                return str(o)
    if hasattr(o, "item") and getattr(o, "size", None) == 1:
        try:
            return _jsonify(o.item())
        except Exception:  # noqa: BLE001
            pass
    return str(o)


def count_parameters(model: torch.nn.Module) -> Dict[str, float]:
    n = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "parameters": n,
        "trainable_parameters": trainable,
        "approx_size_mb": round(n * 4 / 1e6, 3),  # float32
    }
