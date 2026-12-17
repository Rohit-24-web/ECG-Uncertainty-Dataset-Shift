"""Acquire beat-annotated WFDB databases (INCART, SVDB, MIT-BIH) safely.

Why this module exists
----------------------
The first version of section 27 called `wfdb.dl_database(slug, dir)` with no record
list. That downloads the WHOLE database: INCART is 75 records of 30-minute 12-lead
signal at 257 Hz, on the order of 1.6 GB, with no progress output, no timeout and no
bound. On Kaggle it printed "Downloading files..." and sat there burning GPU hours.

Every defect that caused is addressed here:

* **Local first.** An attached Kaggle dataset is used if it holds the records, and the
  search is depth-limited rather than an `rglob` over all of `/kaggle/input` (which
  walks PTB-XL's ~40k files before it can conclude anything).
* **Bounded download.** Only `max_records` records are fetched, by name, with
  `annotators=["atr"]` so no extra annotation sets come along.
* **Hard timeout.** The download runs in a worker thread that is joined with a
  timeout, so a stalled socket cannot block the notebook however wfdb behaves
  internally. A per-record timeout bounds each file as well.
* **Bounded retries** with the failing record named.
* **Partial detection.** A record counts only when its header, annotation and signal
  files are all present and non-empty. A partial download is reported as PARTIAL, never
  as success.
* **Explicit status.** `DATASET_UNAVAILABLE` when nothing usable was obtained. The
  caller skips that dataset and carries on; it never fabricates results.
* **Independence.** Each database is acquired on its own. INCART failing does not stop
  SVDB.

Status values: LOCAL · DOWNLOADED · PARTIAL · DATASET_UNAVAILABLE · DOWNLOAD_DISABLED
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

DB_SLUGS = {"incart": "incartdb", "svdb": "svdb", "mitdb": "mitdb"}

NAME_HINTS = {
    "incart": ("incart", "st-petersburg", "stpetersburg", "incartdb"),
    "svdb": ("svdb", "supraventricular"),
    "mitdb": ("mitdb", "mit-bih-arrhythmia", "mitbih-arrhythmia"),
}

SIGNAL_SUFFIXES = (".dat", ".mat")

LOCAL = "LOCAL"
DOWNLOADED = "DOWNLOADED"
PARTIAL = "PARTIAL"
UNAVAILABLE = "DATASET_UNAVAILABLE"
DOWNLOAD_DISABLED = "DOWNLOAD_DISABLED"


@dataclass
class SourceStatus:
    db: str
    status: str
    directory: Optional[str] = None
    records_available: List[str] = field(default_factory=list)
    records_invalid: Dict[str, str] = field(default_factory=dict)
    downloaded: List[str] = field(default_factory=list)
    failed: Dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0
    detail: str = ""

    @property
    def usable(self) -> bool:
        return self.status in (LOCAL, DOWNLOADED, PARTIAL) and bool(self.records_available)

    def to_dict(self) -> Dict:
        return {"db": self.db, "status": self.status, "directory": self.directory,
                "n_records_available": len(self.records_available),
                "records_available": self.records_available,
                "records_invalid": self.records_invalid,
                "n_downloaded": len(self.downloaded), "downloaded": self.downloaded,
                "failed": self.failed, "seconds": round(self.seconds, 1),
                "detail": self.detail, "usable": self.usable}


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def validate_record(directory: Path, record: str) -> Optional[str]:
    """None if the record is complete and readable; otherwise why it is not."""
    hea = directory / f"{record}.hea"
    if not hea.exists():
        return "missing .hea"
    if hea.stat().st_size == 0:
        return "empty .hea"
    try:
        head = hea.read_text(errors="replace").strip().splitlines()
    except Exception as exc:  # noqa: BLE001
        return f"unreadable .hea: {exc!r}"
    if not head or len(head[0].split()) < 2:
        return "malformed .hea header line"
    atr = directory / f"{record}.atr"
    if not atr.exists() or atr.stat().st_size == 0:
        return "missing or empty .atr annotations"
    if not any((directory / f"{record}{sfx}").exists()
               and (directory / f"{record}{sfx}").stat().st_size > 0
               for sfx in SIGNAL_SUFFIXES):
        return "missing or empty signal file (.dat/.mat)"
    return None


def validate_directory(directory: Path, records: Optional[Sequence[str]] = None):
    """Split a directory's records into (complete, {record: reason})."""
    directory = Path(directory)
    if records is None:
        records = sorted({p.stem for p in directory.glob("*.hea")})
    good, bad = [], {}
    for r in records:
        why = validate_record(directory, r)
        (bad.__setitem__(r, why) if why else good.append(r))
    return good, bad


# --------------------------------------------------------------------------- #
# local discovery
# --------------------------------------------------------------------------- #
def find_local(db: str, search_root: str | Path = "/kaggle/input",
               max_depth: int = 5, min_records: int = 1) -> Optional[Path]:
    """A directory under search_root holding this database's records.

    Depth-limited on purpose: an rglob over /kaggle/input walks every PTB-XL file
    before it can report that nothing is attached.
    """
    base = Path(search_root)
    if not base.exists():
        return None
    hints = NAME_HINTS.get(db, (db,))
    candidates = []
    for depth in range(1, max_depth + 1):
        pattern = "/".join(["*"] * depth + ["*.hea"])
        seen = set()
        for hea in base.glob(pattern):
            d = hea.parent
            if d in seen:
                continue
            seen.add(d)
            if any(h in str(d).lower() for h in hints):
                good, _ = validate_directory(d)
                if len(good) >= min_records:
                    candidates.append((len(good), d))
        if candidates:
            break
    if not candidates:
        return None
    return max(candidates, key=lambda t: t[0])[1]


# --------------------------------------------------------------------------- #
# bounded download
# --------------------------------------------------------------------------- #
def _call_with_timeout(fn, timeout_s: float):
    """Run fn in a worker thread, raising TimeoutError if it overruns.

    wfdb's download path does not expose a timeout, and a stalled socket would
    otherwise block the kernel indefinitely. The worker is left as a daemon so the
    notebook is never held open by it.
    """
    box: "queue.Queue" = queue.Queue(maxsize=1)

    def _run():
        try:
            box.put(("ok", fn()))
        except BaseException as exc:  # noqa: BLE001
            box.put(("err", exc))

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        kind, payload = box.get(timeout=timeout_s)
    except queue.Empty:
        raise TimeoutError(f"no response after {timeout_s:.0f}s")
    if kind == "err":
        raise payload
    return payload


def list_remote_records(db: str, timeout_s: float = 60.0) -> List[str]:
    import wfdb
    slug = DB_SLUGS.get(db, db)
    return list(_call_with_timeout(lambda: wfdb.get_record_list(slug), timeout_s))


def download_subset(db: str, directory: Path, records: Sequence[str],
                    per_record_timeout_s: float = 120.0, retries: int = 2,
                    total_timeout_s: Optional[float] = None,
                    verbose: bool = True) -> SourceStatus:
    """Fetch named records one at a time, with progress, timeouts and retries."""
    import wfdb
    slug = DB_SLUGS.get(db, db)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    st = SourceStatus(db=db, status=PARTIAL, directory=str(directory))
    t0 = time.time()

    for i, rec in enumerate(records, 1):
        if validate_record(directory, rec) is None:
            st.downloaded.append(rec)          # already on disk from an earlier attempt
            continue
        if total_timeout_s is not None and time.time() - t0 > total_timeout_s:
            st.failed[rec] = "total download budget exhausted before this record"
            if verbose:
                print(f"  [{db}] budget exhausted after {len(st.downloaded)} record(s)")
            break
        last = ""
        for attempt in range(1, retries + 2):
            try:
                _call_with_timeout(
                    lambda: wfdb.dl_database(slug, str(directory), records=[rec],
                                             annotators=["atr"], overwrite=False),
                    per_record_timeout_s)
                why = validate_record(directory, rec)
                if why:
                    last = f"incomplete after download: {why}"
                    continue
                st.downloaded.append(rec)
                if verbose:
                    print(f"  [{db}] {i}/{len(records)} {rec} ok "
                          f"({time.time() - t0:.0f}s elapsed)")
                last = ""
                break
            except TimeoutError as exc:
                last = f"timeout on attempt {attempt}: {exc}"
            except Exception as exc:  # noqa: BLE001
                last = f"attempt {attempt} failed: {exc!r}"
        if last:
            st.failed[rec] = last
            if verbose:
                print(f"  [{db}] {i}/{len(records)} {rec} FAILED - {last}")

    st.seconds = time.time() - t0
    good, bad = validate_directory(directory)
    st.records_available, st.records_invalid = good, bad
    if not good:
        st.status = UNAVAILABLE
        st.detail = "no complete record was obtained"
    elif st.failed or len(good) < len(records):
        st.status = PARTIAL
        st.detail = f"{len(good)} of {len(records)} requested records are complete"
    else:
        st.status = DOWNLOADED
        st.detail = f"all {len(good)} requested records downloaded"
    return st


def _is_within(path: Path, root: str | Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def _top_up(db: str, directory: Path, max_records: Optional[int], per_record_timeout_s: float,
            retries: int, total_timeout_s: float, verbose: bool) -> Optional[SourceStatus]:
    """Complete an earlier partial download in `directory`. None if the network is unusable
    (the caller then falls back to whatever is already on disk)."""
    good, _ = validate_directory(directory)
    try:
        remote = [str(r).strip("/") for r in
                  list_remote_records(db, timeout_s=min(60.0, total_timeout_s))]
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"[{db}] {len(good)} record(s) cached; PhysioNet unreachable ({exc!r}) "
                  f"- using the cached records")
        return None
    want = remote[:max_records] if max_records else remote
    missing = [r for r in want if r not in set(good)]
    if not missing:
        return SourceStatus(db=db, status=LOCAL, directory=str(directory),
                            records_available=sorted(set(good) & set(want)) or good,
                            detail=f"download cache complete: {len(want)} record(s)")
    if verbose:
        print(f"[{db}] cache has {len(good)} record(s); fetching {len(missing)} missing")
    return download_subset(db, Path(directory), want, per_record_timeout_s=per_record_timeout_s,
                           retries=retries, total_timeout_s=total_timeout_s, verbose=verbose)


# --------------------------------------------------------------------------- #
# the entry point used by the notebook
# --------------------------------------------------------------------------- #
def acquire(db: str, search_root: str | Path = "/kaggle/input",
            work_dir: str | Path = "/kaggle/working/physionet",
            max_records: int = 20, allow_download: bool = True,
            per_record_timeout_s: float = 120.0, retries: int = 2,
            total_timeout_s: float = 900.0, verbose: bool = True) -> SourceStatus:
    """Return a usable local directory for `db`, or an explicit unavailable status.

    Never raises for an absent or unreachable database: the caller inspects `.status`
    and skips that dataset. Local attachment is always preferred, and no download is
    attempted when the records are already present.
    """
    t0 = time.time()
    local = find_local(db, search_root)
    work = Path(work_dir) / db
    # A folder this function filled itself on an earlier run (it lives under work_dir) is a
    # download cache, not an attached dataset: if that earlier download stopped part-way,
    # fetch the missing records instead of silently using a partial database.
    cache = None
    if local is not None and _is_within(local, work_dir):
        cache = local
    elif local is None and work.exists() and validate_directory(work)[0]:
        cache = work
    if cache is not None and allow_download:
        topped = _top_up(db, cache, max_records, per_record_timeout_s, retries,
                         total_timeout_s, verbose)
        if topped is not None:
            topped.seconds = time.time() - t0
            return topped
    if local is not None:
        good, bad = validate_directory(local)
        st = SourceStatus(db=db, status=LOCAL, directory=str(local),
                          records_available=good, records_invalid=bad,
                          seconds=time.time() - t0,
                          detail=f"attached locally: {len(good)} complete record(s)")
        if verbose:
            print(f"[{db}] found attached at {local} - {len(good)} complete record(s)"
                  + (f", {len(bad)} incomplete" if bad else ""))
        if not good:
            st.status = UNAVAILABLE
            st.detail = "directory found but no record passed validation"
        return st

    if work.exists():
        good, _ = validate_directory(work)
        if good:
            st = SourceStatus(db=db, status=LOCAL, directory=str(work),
                              records_available=good, seconds=time.time() - t0,
                              detail=f"already downloaded in this session: {len(good)} record(s)")
            if verbose:
                print(f"[{db}] reusing {len(good)} record(s) already in {work}")
            return st

    if not allow_download:
        if verbose:
            print(f"[{db}] not attached and downloads are disabled - skipping")
        return SourceStatus(db=db, status=DOWNLOAD_DISABLED, seconds=time.time() - t0,
                            detail="not attached locally and allow_download=False")

    if verbose:
        print(f"[{db}] not attached. Fetching {max_records or 'all'} record(s); "
              f"budget {total_timeout_s:.0f}s, {per_record_timeout_s:.0f}s per record.")
        print(f"[{db}] attaching the Kaggle mirror as an input is far faster than this.")
    try:
        remote = list_remote_records(db, timeout_s=min(60.0, total_timeout_s))
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"[{db}] cannot reach PhysioNet: {exc!r}")
        return SourceStatus(db=db, status=UNAVAILABLE, seconds=time.time() - t0,
                            detail=f"record list unavailable: {exc!r}")
    if not remote:
        return SourceStatus(db=db, status=UNAVAILABLE, seconds=time.time() - t0,
                            detail="remote record list was empty")

    subset = [str(r).strip("/") for r in remote]
    if max_records:                       # 0 / None = every record in the database
        subset = subset[:max_records]
    st = download_subset(db, work, subset, per_record_timeout_s=per_record_timeout_s,
                         retries=retries,
                         total_timeout_s=total_timeout_s - (time.time() - t0),
                         verbose=verbose)
    st.seconds = time.time() - t0
    if verbose:
        print(f"[{db}] {st.status}: {st.detail} ({st.seconds:.0f}s)")
    return st


def write_status(status: SourceStatus, path: str | Path) -> Path:
    """Atomic write: a crash mid-write never corrupts an earlier valid status file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(status.to_dict(), f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def acquire_all(dbs: Sequence[str] = ("incart", "svdb"), io=None, **kw) -> Dict[str, SourceStatus]:
    """Acquire each database independently. One failing never stops the others."""
    out: Dict[str, SourceStatus] = {}
    for db in dbs:
        try:
            st = acquire(db, **kw)
        except Exception as exc:  # noqa: BLE001 - independence is the point
            st = SourceStatus(db=db, status=UNAVAILABLE, detail=f"unexpected error: {exc!r}")
            print(f"[{db}] unexpected error, continuing with the next database: {exc!r}")
        out[db] = st
        if io is not None:
            write_status(st, io.path("logs", f"annotated_source_{db}.json"))
    return out
