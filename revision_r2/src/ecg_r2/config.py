"""Paths, run settings and the model/training configuration of R2.

The training configuration is R1's: the snapshot of configs/config.yaml with the
hyper-parameters R1 recorded in revision_r1/hyperparameters.json. If that record is
missing, the R1 source (hpo_ds12_best.json) is read; if neither exists the required
experiments stop instead of training with defaults.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

R2_ROOT = Path(__file__).resolve().parents[2]          # .../revision_r2
SNAPSHOT = R2_ROOT / "r1_snapshot"

ENV_OVERRIDES = {"ECG_PROJECT_DIR": "project_root", "ECG_DATA_ROOT": "data_root",
                 "R1_SOURCE_DIR": "r1_source", "R1_OUTPUT_ROOT": "r1_outputs",
                 "R2_OUTPUT_ROOT": "r2_outputs"}


class HyperparameterError(RuntimeError):
    pass


@dataclass
class R2Paths:
    project_root: Path
    data_root: Path
    r1_source: Path
    r1_outputs: Path
    previous_results: Path
    old_outputs: Path
    r2_outputs: Path
    venv_python: Path

    def out(self, *parts) -> Path:
        p = self.r2_outputs.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def tables(self, name: str) -> Path:
        return self.out("tables", name)

    def as_dict(self) -> Dict[str, str]:
        return {k: str(v) for k, v in vars(self).items()}


@dataclass
class R2Settings:
    raw: Dict[str, Any]
    paths: R2Paths
    smoke: bool = False
    seeds_main: int = 10
    seeds_cv: int = 3
    seeds_aux: int = 5
    n_boot: int = 5000
    ci_level: float = 0.95
    bootstrap_seed: int = 20261231
    hours: float = 0.0
    num_workers: int = 0
    allow_download: bool = False
    epochs_override: Optional[int] = None
    mc_samples_override: Optional[int] = None
    nested_configs: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _expand(value: str, root: str) -> str:
    return os.path.expanduser(str(value).replace("{project_root}", root))


def load_settings(config_path: Optional[str | Path] = None, smoke: bool = False,
                  overrides: Optional[Dict[str, str]] = None) -> R2Settings:
    config_path = Path(config_path or R2_ROOT / "configs" / "r2_config.yaml")
    raw = yaml.safe_load(config_path.read_text())
    p = dict(raw["paths"])
    for env, key in ENV_OVERRIDES.items():
        if os.environ.get(env):
            p[key] = os.environ[env]
    for k, v in (overrides or {}).items():
        p[k] = v
    root = _expand(p["project_root"], "")
    paths = R2Paths(**{k: Path(_expand(v, root)) for k, v in p.items()})
    run = raw.get("run", {})
    s = R2Settings(raw=raw, paths=paths, smoke=smoke,
                   seeds_main=int(run.get("seeds_main", 10)),
                   seeds_cv=int(run.get("seeds_cv", 3)),
                   seeds_aux=int(run.get("seeds_aux", 5)),
                   n_boot=int(run.get("n_boot", 5000)),
                   ci_level=float(run.get("ci_level", 0.95)),
                   bootstrap_seed=int(run.get("bootstrap_seed", 20261231)),
                   hours=float(os.environ.get("R2_HOURS", run.get("hours", 0)) or 0),
                   num_workers=int(run.get("num_workers", 0)),
                   allow_download=bool(raw.get("data", {}).get("allow_download", False)))
    nb_min = int(run.get("n_boot_min_final", 2000))
    if os.environ.get("R2_NBOOT"):
        s.n_boot = int(os.environ["R2_NBOOT"])
    if smoke:
        sm = raw.get("smoke", {})
        s.seeds_main = s.seeds_cv = s.seeds_aux = int(sm.get("seeds", 1))
        s.n_boot = int(sm.get("n_boot", 200))
        s.epochs_override = int(sm.get("epochs", 1))
        s.mc_samples_override = int(sm.get("mc_samples", 4))
        s.nested_configs = int(sm.get("nested_configs", 1))
    elif s.n_boot < nb_min:
        raise ValueError(f"n_boot={s.n_boot} is below the final minimum {nb_min}; final "
                         "analyses may not silently use fewer bootstrap replicates")
    s.extra["n_boot_min_final"] = nb_min
    s.extra["min_free_disk_gb"] = float(run.get("min_free_disk_gb", 5))
    s.extra["data"] = raw.get("data", {})
    return s


# --------------------------------------------------------------------------- #
# R1 training configuration
# --------------------------------------------------------------------------- #
def _find_hparams(settings: R2Settings) -> Dict[str, Any]:
    """R1's recorded hyper-parameters; raises if none can be found."""
    p = settings.paths
    rec = p.r1_outputs / "hyperparameters.json"
    if rec.exists():
        d = json.loads(rec.read_text())
        d["_source"] = str(rec)
        return d
    candidates = [p.old_outputs / "results" / "logs" / "hpo_ds12_best.json"]
    candidates += sorted(p.previous_results.glob("**/hpo_ds12_best.json")) \
        if p.previous_results.exists() else []
    for c in candidates:
        if c.exists():
            hp = json.loads(c.read_text()).get("ResNet1D", {}).get("hp")
            if hp:
                d = {"learning_rate": hp["learning_rate"], "weight_decay": hp["weight_decay"],
                     "batch_size": hp["batch_size"],
                     "class_weight_power": hp["class_weight_power"],
                     "dropout": hp["dropout"], "_source": str(c)}
                return d
    raise HyperparameterError(
        "R1 hyper-parameters not found (looked for revision_r1/hyperparameters.json and "
        "hpo_ds12_best.json). R2 will not train with config defaults; restore the file or "
        "pass --allow-default-hparams deliberately.")


def r1_model_config(settings: R2Settings, allow_default_hparams: bool = False):
    """The R1 Config object used for every R2 model (4 classes)."""
    from .r1_resolver import ensure_snapshot_on_path
    ensure_snapshot_on_path()
    from src.utils import load_config
    cfg = load_config(SNAPSHOT / "configs" / "config.yaml")
    cfg.data.num_classes, cfg.data.class_names = 4, ["N", "S", "V", "F"]
    try:
        hp = _find_hparams(settings)
    except HyperparameterError:
        if settings.smoke or allow_default_hparams:
            hp = {"_source": "config defaults (smoke test or --allow-default-hparams)"}
        else:
            raise
    t = cfg.training
    if "learning_rate" in hp:
        t.learning_rate, t.weight_decay = float(hp["learning_rate"]), float(hp["weight_decay"])
        t.batch_size, t.class_weight_power = int(hp["batch_size"]), float(hp["class_weight_power"])
        cfg.model.dropout = float(hp["dropout"])
    if "epochs_max" in hp:
        t.epochs = int(hp["epochs_max"])
    if "early_stopping_patience" in hp:
        t.patience = int(hp["early_stopping_patience"])
    if "mc_samples" in hp:
        cfg.uncertainty.mc_samples = int(hp["mc_samples"])
    t.num_workers = settings.num_workers
    if settings.epochs_override:
        t.epochs, t.patience = settings.epochs_override, 99
    if settings.mc_samples_override:
        cfg.uncertainty.mc_samples = settings.mc_samples_override
    cfg["r2_hparam_source"] = hp.get("_source")
    return cfg


def training_signature(cfg) -> Dict[str, Any]:
    """The configuration values that determine a trained model (part of fingerprints)."""
    t = cfg.training
    return {"learning_rate": float(t.learning_rate), "weight_decay": float(t.weight_decay),
            "batch_size": int(t.batch_size), "class_weight_power": float(t.class_weight_power),
            "imbalance": str(t.imbalance), "epochs": int(t.epochs), "patience": int(t.patience),
            "loss": str(t.get("loss", "ce")), "optimizer": str(t.get("optimizer", "adamw")),
            "scheduler": str(t.get("scheduler", "cosine")), "grad_clip": t.grad_clip,
            "monitor": str(t.monitor), "dropout": float(cfg.model.dropout),
            "channels": list(cfg.model.channels), "input_length": int(cfg.representation.input_length),
            "sampling_rate": float(cfg.representation.sampling_rate),
            "deterministic": bool(cfg.experiment.deterministic),
            "mc_samples": int(cfg.uncertainty.mc_samples)}


def with_hparams(cfg, hp: Dict[str, float]):
    """Copy of cfg with nested-CV hyper-parameters applied."""
    c = copy.deepcopy(cfg)
    if "learning_rate" in hp:
        c.training.learning_rate = float(hp["learning_rate"])
    if "dropout" in hp:
        c.model.dropout = float(hp["dropout"])
    if "class_weight_power" in hp:
        c.training.class_weight_power = float(hp["class_weight_power"])
    return c
