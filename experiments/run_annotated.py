"""Section 27: beat-annotated external datasets (INCART, SVDB), resumably.

Runs independently of training. Given a restored output root it needs only `cfg`, `io`,
`data` and the multi-seed `rows`; no model is retrained.

Design points, each answering a way the first version wasted a Kaggle session:

* Acquisition is delegated to `src.data.annotated_sources`, which prefers an attached
  Kaggle dataset and bounds every download.
* Records are processed ONE AT A TIME and each one's beats are cached to its own .npz,
  so an interruption costs at most the record in flight.
* A status file records completed and failed record ids after every record, written
  atomically, so a resumed session skips what already succeeded.
* The deadline is checked before each record. Stopping on the deadline is reported as
  PARTIAL and never as a completed experiment.
* Each database is independent: INCART failing leaves SVDB to run normally.
* Beat labels come from the .atr annotations. They are never record-level diagnoses
  broadcast to beats, and the resulting rows are flagged "beat annotations" so they can
  never be confused with the PTB-XL proxy labels.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.data.annotated_sources import acquire_all, validate_record
from src.data.beat_annotated import BeatSet, load_annotated


def _atomic_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _cache_dir(io, db: str) -> Path:
    d = Path(io.root) / "cache" / "annotated" / db
    d.mkdir(parents=True, exist_ok=True)
    return d


def _progress_path(io, db: str) -> Path:
    return io.path("logs", f"annotated_progress_{db}.json")


def load_progress(io, db: str) -> Dict:
    p = _progress_path(io, db)
    if not p.exists():
        return {"db": db, "completed": [], "failed": {}, "status": "NOT_STARTED"}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001 - a truncated progress file simply restarts the db
        return {"db": db, "completed": [], "failed": {}, "status": "NOT_STARTED"}


def load_records_resumable(db: str, directory: str | Path, records: Sequence[str],
                           cfg, io, deadline: Optional[float] = None,
                           peaks: str = "annotation", verbose: bool = True,
                           max_beats_per_record: Optional[int] = None) -> Dict:
    """Extract beats record by record, caching and resuming.

    Returns a status dict; the beats themselves are assembled by `collect_beats`.
    """
    directory = Path(directory)
    cache = _cache_dir(io, db)
    prog = load_progress(io, db)
    completed: List[str] = [r for r in prog.get("completed", [])
                            if (cache / f"{r}.npz").exists()]
    failed: Dict[str, str] = dict(prog.get("failed", {}))
    todo = [r for r in records if r not in completed]
    stopped_on_deadline = False

    if verbose and completed:
        print(f"  [{db}] resuming: {len(completed)} record(s) already cached")

    for i, rec in enumerate(todo, 1):
        if deadline is not None and time.time() > deadline:
            stopped_on_deadline = True
            if verbose:
                print(f"  [{db}] time budget reached after {len(completed)} record(s) "
                      f"- progress saved, resume in a new session")
            break
        why = validate_record(directory, rec)
        if why:
            failed[rec] = f"invalid before load: {why}"
            continue
        try:
            bs = load_annotated(directory, db, cfg, records=[rec], peaks=peaks,
                                max_beats_per_record=max_beats_per_record)
            if bs.X.shape[0] == 0:
                failed[rec] = "no beats extracted"
            else:
                np.savez_compressed(cache / f"{rec}.npz", X=bs.X.astype(np.float32),
                                    y=bs.y.astype(np.int64),
                                    record=np.asarray([str(r) for r in bs.record]))
                completed.append(rec)
                failed.pop(rec, None)
                if verbose:
                    print(f"  [{db}] {i}/{len(todo)} {rec}: {bs.X.shape[0]} beats")
        except Exception as exc:  # noqa: BLE001 - one bad record must not stop the rest
            failed[rec] = f"load error: {exc!r}"
            if verbose:
                print(f"  [{db}] {i}/{len(todo)} {rec} FAILED: {exc!r}")
        _atomic_json({"db": db, "completed": completed, "failed": failed,
                      "status": "IN_PROGRESS", "directory": str(directory)},
                     _progress_path(io, db))

    status = ("PARTIAL" if stopped_on_deadline or failed or
              len(completed) < len(records) else "COMPLETE")
    if not completed:
        status = "NO_RECORDS_LOADED"
    out = {"db": db, "completed": completed, "failed": failed, "status": status,
           "directory": str(directory), "n_requested": len(records),
           "stopped_on_deadline": stopped_on_deadline}
    _atomic_json(out, _progress_path(io, db))
    return out


def collect_beats(db: str, io) -> Optional[BeatSet]:
    """Assemble every cached record into one BeatSet, or None if nothing is cached."""
    cache = _cache_dir(io, db)
    files = sorted(cache.glob("*.npz"))
    if not files:
        return None
    Xs, ys, rs = [], [], []
    for f in files:
        try:
            z = np.load(f, allow_pickle=False)
        except Exception:  # noqa: BLE001 - skip a half-written cache file
            continue
        Xs.append(z["X"]); ys.append(z["y"]); rs.append(z["record"])
    if not Xs:
        return None
    return BeatSet(X=np.concatenate(Xs), y=np.concatenate(ys),
                   record=np.concatenate(rs), source=db, lead_used={}, skipped={})


def run_annotated_section(cfg, io, data, rows, device, deadline: Optional[float] = None,
                          dbs: Sequence[str] = ("incart", "svdb"),
                          max_records: int = 20, allow_download: bool = True,
                          search_root: str = "/kaggle/input",
                          n_boot: int = 1000, run_benchmark: bool = True,
                          verbose: bool = True,
                          work_dir: Optional[str] = None,
                          download_timeout_s: float = 900.0,
                          per_record_timeout_s: float = 120.0,
                          max_beats_per_record: Optional[int] = None) -> Dict:
    """Acquire, load and benchmark the annotated databases. Never raises for a missing
    dataset; the report says what happened to each one."""
    report: Dict[str, Dict] = {}
    kw = {} if work_dir is None else {"work_dir": work_dir}
    sources = acquire_all(dbs, io=io, search_root=search_root, max_records=max_records,
                          allow_download=allow_download, verbose=verbose,
                          total_timeout_s=download_timeout_s,
                          per_record_timeout_s=per_record_timeout_s, **kw)

    beat_sets: Dict[str, BeatSet] = {}
    for db in dbs:
        st = sources[db]
        if not st.usable:
            report[db] = {"source_status": st.status, "detail": st.detail,
                          "beats": 0, "status": "SKIPPED"}
            if verbose:
                print(f"[{db}] {st.status} - skipped, continuing with the next database")
            continue
        # A locally attached database may hold every record; the same max_records cap
        # applies so the detector benchmark's cost stays bounded and predictable.
        recs = sorted(st.records_available)
        if max_records:
            recs = recs[:max_records]
        prog = load_records_resumable(db, st.directory, recs, cfg, io,
                                      deadline=deadline, verbose=verbose,
                                      max_beats_per_record=max_beats_per_record)
        bs = collect_beats(db, io)
        if bs is None:
            report[db] = {"source_status": st.status, "loading_status": prog["status"],
                          "beats": 0, "status": "NO_BEATS",
                          "failed_records": prog["failed"]}
            continue
        beat_sets[db] = bs
        report[db] = {
            "source_status": st.status, "source_directory": st.directory,
            "loading_status": prog["status"],
            "stopped_on_deadline": prog["stopped_on_deadline"],
            "n_records_completed": len(prog["completed"]),
            "n_records_requested": prog["n_requested"],
            "failed_records": prog["failed"],
            "beats": int(bs.X.shape[0]),
            "class_counts": bs.class_counts(),
            "label_provenance": "beat-level .atr annotations (NOT record-level diagnoses)",
            "status": prog["status"],
        }
        if verbose:
            print(f"[{db}] {bs.X.shape[0]} beats from {len(set(bs.record.tolist()))} "
                  f"record(s), classes {bs.class_counts()} [{prog['status']}]")

    _atomic_json(report, Path(io.path("logs", "revision_annotated_datasets.json")))

    detector_df = None
    if run_benchmark and beat_sets:
        from experiments.revision_detectors import run_detector_benchmark
        ext = {db: (bs.X, bs.y, bs.record) for db, bs in beat_sets.items()}
        detector_df = run_detector_benchmark(rows, data, ext, cfg, io, device,
                                             n_boot=n_boot, deadline=deadline)
    elif verbose:
        print("no annotated database was loaded - detector benchmark skipped")

    return {"report": report, "beat_sets": beat_sets, "sources": sources,
            "detector_df": detector_df}
