"""Shared run context and helpers for the R2 experiments."""
from __future__ import annotations

import json
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ecg_r2.bootstrap import ClassificationBootstrap, align_runs
from ecg_r2.constants import DS1, DS2, VAL5
from ecg_r2.features import Bundle
from ecg_r2.io import append_log, atomic_write_json, read_table, write_table
from ecg_r2.status import Partial, StatusBook
from ecg_r2.training import (DeadlineReached, GracefulStop, arm_spec, load_predictions,
                             train_eval)

STOP_FILE_NAME = "STOP_REQUESTED"


@dataclass
class Ctx:
    settings: object
    cfg: object
    data: object                     # ecg_r2.data.R2Data
    device: object
    out: Path                        # output root of this run (real or smoke)
    status: StatusBook
    mode: str = "required"
    extended: bool = False
    deadline: Optional[float] = None
    memo: Dict = field(default_factory=dict)
    _stop: bool = False

    # ------------------------------------------------------------------ #
    def tables(self, name: str) -> Path:
        p = self.out / "tables" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def path(self, *parts) -> Path:
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def log(self, msg: str):
        print(msg, flush=True)
        append_log(self.out / "logs" / "r2_pipeline.log", msg)

    def stop_requested(self) -> bool:
        if self._stop or (self.out / STOP_FILE_NAME).exists():
            self._stop = True
        return self._stop

    def seeds(self, kind: str) -> List[int]:
        n = {"main": self.settings.seeds_main, "cv": self.settings.seeds_cv,
             "aux": self.settings.seeds_aux}[kind]
        return list(range(int(n)))

    @property
    def n_boot(self) -> int:
        return int(self.settings.n_boot)

    @property
    def level(self) -> float:
        return float(self.settings.ci_level)

    def boot_seed(self, *keys) -> int:
        import zlib
        return int(self.settings.bootstrap_seed + zlib.crc32("|".join(map(str, keys)).encode()) % 100000)

    def r1_root(self) -> Path:
        return Path(self.settings.paths.r1_outputs)


def install_signal_handlers(ctx: Ctx):
    def handler(signum, frame):
        if ctx._stop:
            raise KeyboardInterrupt
        ctx._stop = True
        ctx.log(f"signal {signum}: finishing the current epoch / step, then stopping "
                "(send again to stop immediately)")
    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(s, handler)
        except (ValueError, OSError):
            pass


# --------------------------------------------------------------------------- #
# describing parts for fingerprints
# --------------------------------------------------------------------------- #
def describe(parts: Sequence[Tuple[str, Sequence[str], bool]], segments=None) -> List:
    """[(db, records, use_subsample)] -> JSON description (part of run fingerprints)."""
    out = []
    for db, recs, sub in parts:
        d = {"db": db, "records": sorted(map(str, recs)), "subsample": bool(sub)}
        if segments:
            d["segments"] = {r: segments[r] for r in sorted(recs) if r in segments}
        out.append(d)
    return out


def bundle_of(ctx: Ctx, parts, feature_set: str, pipe, segments=None) -> Bundle:
    bs = []
    for db, recs, sub in parts:
        if not recs:
            continue
        bs.append(ctx.data.bundle(db, list(recs), feature_set, pipe, use_subsample=sub,
                                  segment_of=segments))
    return Bundle.concat(bs)


def train_arm_seeds(ctx: Ctx, experiment: str, split_name: str, arms: Sequence[str],
                    seeds: Sequence[int], train_parts, val_parts,
                    eval_parts: Dict[str, Tuple], pipe_override=None, segments=None,
                    extra: Optional[Dict] = None, cfg=None) -> List[Dict]:
    """Train every (arm, seed) of one split; returns result dicts. eval_parts:
    {name: ([(db, records, sub)], pipe or None, segments or None)}."""
    cfg = cfg or ctx.cfg
    out, stopped = [], False
    for a in arms:
        arm = arm_spec(a)
        if pipe_override is not None:
            from dataclasses import replace
            p = replace(arm["pipe"], **pipe_override)
            arm = dict(arm, pipe=p, pipeline=p.describe())
        tr = bundle_of(ctx, train_parts, arm["feature_set"], arm["pipe"], segments)
        va = bundle_of(ctx, val_parts, arm["feature_set"], arm["pipe"], segments)
        evals = {}
        for name, (parts, pipe, segs) in eval_parts.items():
            parts = [(db, r, s) for db, r, s in parts if ctx.data.has(db)]
            if not parts:
                continue
            b = bundle_of(ctx, parts, arm["feature_set"], pipe or arm["pipe"], segs)
            if len(b):
                evals[name] = b
        for s in seeds:
            if ctx.stop_requested():
                raise Partial(f"stop requested; {len(out)} runs finished in {experiment}/{split_name}")
            try:
                r = train_eval(ctx.out, arm, tr, va, evals, s, cfg, ctx.device,
                               describe(train_parts, segments), describe(val_parts, segments),
                               [experiment], extra=extra, stop_check=ctx.stop_requested,
                               deadline=ctx.deadline, split_name=split_name)
            except GracefulStop as g:
                raise Partial(f"{experiment}/{split_name}/{a}/s{s}: {g}")
            except DeadlineReached:
                stopped = True
                continue
            r["split"] = split_name
            out.append(r)
            ctx.log(f"  {experiment} {split_name} {a} s{s}: " + "  ".join(
                f"{k} F1 {v['macro_f1']:.3f}" for k, v in r["evals"].items()))
    if stopped:
        raise Partial(f"time budget reached in {experiment}/{split_name}: {len(out)} runs finished")
    return out


def runs_rows(results: Iterable[Dict], experiment: str, protocol: str) -> List[Dict]:
    rows = []
    for r in results:
        for ev, m in r["evals"].items():
            rows.append({"experiment": experiment, "protocol": protocol, "split": r.get("split"),
                         "arm": r["arm"], "seed": r["seed"], "run_id": r["run_id"], "eval": ev,
                         "best_epoch": r.get("best_epoch"),
                         "best_val_macro_f1": r.get("best_val_macro_f1"),
                         "n_train": r.get("n_train"), "n_val": r.get("n_val"),
                         **{k: v for k, v in m.items() if not isinstance(v, (list, dict))}})
    return rows


# --------------------------------------------------------------------------- #
# predictions -> bootstrap
# --------------------------------------------------------------------------- #
def r2_runs(ctx: Ctx, results: Sequence[Dict], arm: str, eval_name: str,
            splits: Optional[Sequence[str]] = None) -> List[Dict]:
    """Prediction dicts (one per seed; CV folds of a seed concatenated) for one arm/eval."""
    by_seed: Dict[int, List[Dict]] = {}
    for r in results:
        if r["arm"] != arm or eval_name not in r["evals"]:
            continue
        if splits is not None and not (set(splits) & set(r.get("splits", [r.get("split")]))):
            continue
        f = ctx.out / "predictions" / f"{r['run_id']}__{eval_name}.npz"
        if f.exists():
            by_seed.setdefault(int(r["seed"]), []).append(load_predictions(f))
    out = []
    for s in sorted(by_seed):
        parts = by_seed[s]
        if splits is not None and len(parts) < len(splits):
            continue                                   # incomplete CV seed: not pooled
        d = {k: np.concatenate([p[k] for p in parts]) for k in
             ("beat_id", "record", "patient", "y", "pred", "probs", "mc_entropy")}
        d["cluster"], d["seed"] = d["patient"], s
        out.append(d)
    return out


def r1_runs(ctx: Ctx, experiment: str, arm: str, splits: Sequence[str], eval_name: str,
            seeds: Sequence[int], patient_of, db: str, exclude_records: Sequence[str] = (),
            pool: bool = False) -> List[Dict]:
    """R1 prediction files (read only), with the patient cluster attached. R1 files carry
    record ids but no beat ids; pairing across arms is then at the cluster level, after
    checking that both arms have the same per-record label counts."""
    from ecg_r2.training import r1_run_id
    root = ctx.r1_root() / "predictions"
    out = []
    for s in seeds:
        parts = []
        for sp in splits:
            f = root / f"{r1_run_id(experiment, arm, sp, s)}_{eval_name}.npz"
            if not f.exists():
                parts = None
                break
            z = np.load(f, allow_pickle=False)
            parts.append({"y": z["y_true"].astype(np.int64), "pred": z["y_pred"].astype(np.int64),
                          "probs": z["probs"], "mc_entropy": z["mc_entropy"],
                          "record": z["record"].astype(str)})
        if not parts:
            continue
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        keep = ~np.isin(d["record"], list(exclude_records))
        d = {k: v[keep] for k, v in d.items()}
        d["cluster"] = np.array([patient_of(db, r) for r in d["record"]])
        d["patient"], d["seed"] = d["cluster"], s
        out.append(d)
    return out


def label_profile(run: Dict) -> Dict[str, Tuple[int, ...]]:
    prof = {}
    for r in np.unique(run["record"]):
        m = run["record"] == r
        prof[str(r)] = tuple(np.bincount(run["y"][m], minlength=4)[:4].tolist())
    return prof


def same_population(runs_a: Sequence[Dict], runs_b: Sequence[Dict]) -> bool:
    """True if both sets of runs were evaluated on identical beats (beat ids), or, for R1
    files without beat ids, on the same records with identical per-record label counts."""
    ra, rb = runs_a[0], runs_b[0]
    if "beat_id" in ra and "beat_id" in rb:
        return set(ra["beat_id"].tolist()) == set(rb["beat_id"].tolist())
    return label_profile(ra) == label_profile(rb)


def paired_aligned(runs_a: List[Dict], runs_b: List[Dict]) -> Tuple[List[Dict], List[Dict], str]:
    """Align two arms' runs for pairing: by beat id when available (labels verified),
    otherwise cluster-level pairing after the label-profile check."""
    if runs_a and runs_b and "beat_id" in runs_a[0] and "beat_id" in runs_b[0]:
        ids = runs_a[0]["beat_id"]
        A = align_runs(runs_a, ids)
        B = align_runs(runs_b, ids)
        if not np.array_equal(A[0]["y"], B[0]["y"]):
            raise ValueError("labels differ between arms for the same beat ids")
        return A, B, "beat-level (identical beat ids, labels verified)"
    if not same_population(runs_a, runs_b):
        raise ValueError("arms were evaluated on different beats; pairing refused")
    return list(runs_a), list(runs_b), "cluster-level (R1 files: same records and label counts)"


def summarise_runs(ctx: Ctx, runs: List[Dict], key: Sequence, extra: Dict) -> Dict:
    clusters = np.unique(np.concatenate([r["cluster"] for r in runs]))
    cb = ClassificationBootstrap(clusters, ctx.n_boot, ctx.boot_seed(*key))
    res = cb.evaluate(runs, ctx.level)
    from ecg_r2.metrics import ece, uncertainty_metrics
    res["ece_seed_mean"] = float(np.mean([ece(r["probs"], r["y"]) for r in runs]))
    um = [uncertainty_metrics(r["probs"], r["y"], r["mc_entropy"]) for r in runs]
    res["error_detection_auroc_seed_mean"] = float(np.nanmean([u["error_detection_auroc"] for u in um]))
    res["acc_at_cov90_seed_mean"] = float(np.nanmean([u["acc_at_cov90"] for u in um]))
    res["n_records"] = int(len(np.unique(np.concatenate([r["record"] for r in runs]))))
    res["estimand"] = "macro_f1 = seed mean of pooled-confusion macro-F1 (present-or-predicted classes)"
    res["ci_method"] = (f"patient-cluster bootstrap, {ctx.n_boot} replicates, seed-conditional "
                        "percentile interval; *_ci_hier_* also resamples seeds")
    return {**extra, **res}


def paired_rows(ctx: Ctx, comps, runs_by_arm: Dict[str, List[Dict]], key: Sequence,
                extra: Dict, family: str) -> List[Dict]:
    """Paired comparisons within one family (Holm applied here)."""
    from ecg_r2.bootstrap import holm
    rows = []
    for a, b, q in comps:
        if not runs_by_arm.get(a) or not runs_by_arm.get(b):
            rows.append({**extra, "a": a, "b": b, "question": q, "family": family,
                         "status": "missing predictions"})
            continue
        try:
            A, B, how = paired_aligned(runs_by_arm[a], runs_by_arm[b])
        except ValueError as exc:
            rows.append({**extra, "a": a, "b": b, "question": q, "family": family,
                         "status": f"not paired: {exc}"})
            continue
        n = min(len(A), len(B))
        clusters = np.unique(np.concatenate([r["cluster"] for r in A]))
        cb = ClassificationBootstrap(clusters, ctx.n_boot, ctx.boot_seed(*key, family))
        r = cb.paired(A[:n], B[:n], ctx.level)
        rows.append({**extra, "a": a, "b": b, "question": q, "family": family, "pairing": how,
                     "status": "ok", **r})
    ok = [i for i, r in enumerate(rows) if r.get("status") == "ok"]
    adj = holm([rows[i]["p_value"] for i in ok])
    for i, h in zip(ok, adj):
        rows[i]["p_holm"] = h
        rows[i]["significant_holm_0.05"] = bool(h < 0.05)
        rows[i]["direction"] = ("a better" if rows[i]["difference"] > 0 else "b better") \
            if h < 0.05 else "not significant (no equivalence implied)"
        rows[i]["family_size"] = len(ok)
    return rows


def load_results(ctx: Ctx, experiment: str) -> List[Dict]:
    """All run results whose meta lists this experiment."""
    out = []
    for f in sorted((ctx.out / "runs").glob("*/result.json")):
        r = json.loads(f.read_text())
        if experiment in r.get("experiments", []):
            out.append(r)
    return out


def e1_results(ctx: Ctx) -> Dict[str, List[Dict]]:
    """E1 strict results from this session, or from disk when E1 ran earlier."""
    if ctx.memo.get("e1_results"):
        return ctx.memo["e1_results"]
    res = {"ds12": [], "swap": [], "cv": []}
    for r in load_results(ctx, "E1"):
        sp = set(r.get("splits", []))
        if "strict_ds12" in sp:
            res["ds12"].append(dict(r, split="strict_ds12"))
        if "strict_swap" in sp:
            res["swap"].append(dict(r, split="strict_swap"))
        cvs = [s for s in sp if s.startswith("strict_cv")]
        if cvs:
            res["cv"].append(dict(r, split=cvs[0]))
    ctx.memo["e1_results"] = res
    return res
