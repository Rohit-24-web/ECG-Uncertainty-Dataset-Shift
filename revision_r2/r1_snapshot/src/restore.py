"""Recover finished and partial training runs from earlier Kaggle sessions.

Kaggle stops a session after 12 h. Each earlier session's `/kaggle/working` can be
attached to a new session as an input ("Notebook Output Files"), where it appears
read-only somewhere under `/kaggle/input`. This module finds every such
`ecg_project_out` folder, works out run by run what each one holds, and copies the
usable files into the writable output root so the sweeps can skip them.

A run is identified by its experiment id. The files that belong to it are:

    results/logs/<id>_result.json        final metrics (written last)
    results/logs/<id>_history.json       per-epoch curve
    results/predictions/<id>_test.npz    test predictions and scores
    results/predictions/<id>_ood.npz     external-domain scores (if PTB-XL ran)
    checkpoints/<id>.best.pt             weights of the best epoch
    checkpoints/<id>.pt                  last-epoch state, used to resume training

Classification, per source and per id:

    COMPLETE   result json parses AND .best.pt exists (neural)  -> copied, run is skipped
               result json parses, no checkpoint needed (SVM)   -> copied, run is skipped
    PARTIAL    .pt and .best.pt exist but no result json (session killed mid-run)
               -> both checkpoints copied, training resumes from the saved epoch.
               A .pt without .best.pt cannot be resumed correctly and is ignored.
    RESULT_ONLY result json without its checkpoint
               -> NOT treated as complete: Part II and the matched-OOD sweep need
                  the weights, so the run is retrained

Figures, CSV tables and ecg_results.zip are deliberately ignored: none of them can
stand in for a trained model.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_NO_CHECKPOINT_MODELS = ("SVM_",)          # experiment-id prefixes trained without torch


def find_output_roots(search_root: str | Path = "/kaggle/input", max_depth: int = 6,
                      exclude: Optional[Path] = None) -> List[Path]:
    """Every `ecg_project_out` folder under search_root that holds run records.

    Depth-limited glob: PTB-XL holds tens of thousands of files and a full rglob
    over /kaggle/input wastes minutes.
    """
    base = Path(search_root)
    found: List[Path] = []
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * (depth - 1) + ["ecg_project_out"])
        for p in base.glob(pattern):
            if not p.is_dir() or (exclude is not None and p.resolve() == exclude.resolve()):
                continue
            if (p / "results" / "logs").is_dir() or (p / "checkpoints").is_dir():
                found.append(p)
    return sorted(set(found), key=str)


def _valid_json(p: Path) -> Optional[dict]:
    try:
        with open(p) as f:
            d = json.load(f)
        return d if isinstance(d, dict) and d.get("experiment_id") else None
    except Exception:  # noqa: BLE001 - truncated or partial writes are simply unusable
        return None


def _needs_checkpoint(exp_id: str) -> bool:
    return not exp_id.startswith(_NO_CHECKPOINT_MODELS)


def _last_epoch(pt: Path) -> int:
    try:
        import torch
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        return int(ck.get("epoch", -1))
    except Exception:  # noqa: BLE001
        return -1


def inventory(root: Path) -> Dict[str, Dict]:
    """Per experiment id: what this output root holds and how usable it is."""
    logs, preds, ckpt = root / "results" / "logs", root / "results" / "predictions", root / "checkpoints"
    ids = set()
    if logs.is_dir():
        ids |= {p.name[:-len("_result.json")] for p in logs.glob("*_result.json")}
    if ckpt.is_dir():
        ids |= {p.name[:-len(".best.pt")] for p in ckpt.glob("*.best.pt")}
        ids |= {p.stem for p in ckpt.glob("*.pt") if not p.name.endswith(".best.pt")}
    out = {}
    for i in sorted(ids):
        res = _valid_json(logs / f"{i}_result.json") if logs.is_dir() else None
        best, last = ckpt / f"{i}.best.pt", ckpt / f"{i}.pt"
        has_best = best.exists() and best.stat().st_size > 0
        has_last = last.exists() and last.stat().st_size > 0
        if res is not None and (has_best or not _needs_checkpoint(i)):
            status = "COMPLETE"
        elif has_last and has_best:
            status = "PARTIAL"      # resumable: training state + best-epoch weights
        elif res is not None:
            status = "RESULT_ONLY"
        else:
            continue
        out[i] = {"status": status, "result": res is not None, "best": has_best,
                  "last": has_last, "split_metrics": bool(res and res.get("split_metrics"))}
    return out


def _run_files(root: Path, exp_id: str) -> List[Path]:
    r = root / "results"
    return [p for p in (r / "logs" / f"{exp_id}_result.json",
                        r / "logs" / f"{exp_id}_history.json",
                        r / "predictions" / f"{exp_id}_test.npz",
                        r / "predictions" / f"{exp_id}_ood.npz",
                        root / "checkpoints" / f"{exp_id}.best.pt",
                        root / "checkpoints" / f"{exp_id}.pt") if p.exists()]


def restore_runs(dest_root: str | Path, sources: Optional[Iterable[Path]] = None,
                 search_root: str | Path = "/kaggle/input", verbose: bool = True) -> Dict:
    """Copy usable runs from earlier sessions into dest_root. Never overwrites a
    destination run that is already complete."""
    dest = Path(dest_root)
    sources = list(sources) if sources is not None else find_output_roots(search_root, exclude=dest)
    already = {i for i, v in inventory(dest).items() if v["status"] == "COMPLETE"} if dest.exists() else set()

    inv = {s: inventory(s) for s in sources}
    per_source = {str(s): {k: sum(v["status"] == k for v in d.values())
                           for k in ("COMPLETE", "PARTIAL", "RESULT_ONLY")}
                  for s, d in inv.items()}

    chosen: Dict[str, Path] = {}
    for exp_id in sorted({i for d in inv.values() for i in d}):
        if exp_id in already:
            continue
        complete = [s for s in sources if inv[s].get(exp_id, {}).get("status") == "COMPLETE"]
        if complete:
            # Prefer a record written by the newer code (it carries train/val/test
            # split metrics); otherwise the first complete copy.
            complete.sort(key=lambda s: not inv[s][exp_id]["split_metrics"])
            chosen[exp_id] = complete[0]
            continue
        partial = [s for s in sources if inv[s].get(exp_id, {}).get("status") == "PARTIAL"
                   and inv[s][exp_id]["last"]]
        if partial:          # resume from whichever session got furthest
            chosen[exp_id] = max(partial, key=lambda s: _last_epoch(s / "checkpoints" / f"{exp_id}.pt"))

    restored = {"COMPLETE": [], "PARTIAL": []}
    for exp_id, src in chosen.items():
        for f in _run_files(src, exp_id):
            rel = f.relative_to(src)
            if inv[src][exp_id]["status"] == "PARTIAL" and rel.parts[0] == "results":
                continue           # a partial run has no trustworthy results yet
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
        restored[inv[src][exp_id]["status"]].append(exp_id)

    final = inventory(dest) if dest.exists() else {}
    report = {
        "sources": [str(s) for s in sources],
        "per_source": per_source,
        "already_complete_in_destination": len(already),
        "restored_complete": len(restored["COMPLETE"]),
        "restored_partial_for_resume": len(restored["PARTIAL"]),
        "result_only_ignored": sorted({i for d in inv.values() for i, v in d.items()
                                       if v["status"] == "RESULT_ONLY" and i not in chosen
                                       and i not in already}),
        "destination_complete_runs": sum(v["status"] == "COMPLETE" for v in final.values()),
        "destination_checkpoints": len(list((dest / "checkpoints").glob("*.best.pt")))
                                   if (dest / "checkpoints").is_dir() else 0,
    }
    if verbose:
        print_restore_report(report)
    return report


def print_restore_report(r: Dict) -> None:
    if not r["sources"]:
        print("No earlier output found under /kaggle/input - every run will be trained.")
        return
    print("Earlier outputs found:")
    for s in r["sources"]:
        c = r["per_source"][s]
        print(f"  {s}\n      complete {c['COMPLETE']:>3} | partial {c['PARTIAL']:>3} | "
              f"result-without-checkpoint {c['RESULT_ONLY']:>3}")
    print(f"restored complete runs        : {r['restored_complete']}")
    print(f"restored partial runs (resume): {r['restored_partial_for_resume']}")
    if r["result_only_ignored"]:
        print(f"ignored (result json but no checkpoint, will retrain): {len(r['result_only_ignored'])}")
    print(f"=> complete runs now available: {r['destination_complete_runs']} "
          f"(best checkpoints on disk: {r['destination_checkpoints']})")
