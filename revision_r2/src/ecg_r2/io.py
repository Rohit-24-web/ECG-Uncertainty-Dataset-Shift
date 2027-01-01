"""Atomic file writing, JSON conversion, hashing and fingerprints.

Every result file of R2 is written through these functions: the bytes go to a temporary file
in the same folder, are flushed to disk, and replace the target in one rename. An
interrupted write therefore leaves either the old file or the new one, never half a file.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io as _io
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def to_jsonable(o: Any) -> Any:
    """Convert NumPy, pandas, Path, dataclass-like and datetime objects to JSON types.
    Non-finite floats become None (JSON has no NaN)."""
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        pd = None
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, (int,)) and not isinstance(o, bool):
        return int(o)
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.ndarray):
        return [to_jsonable(x) for x in o.tolist()]
    if isinstance(o, (Path,)):
        return str(o)
    if isinstance(o, (_dt.datetime, _dt.date)):
        return o.isoformat()
    if pd is not None:
        if isinstance(o, pd.DataFrame):
            return [to_jsonable(r) for r in o.to_dict(orient="records")]
        if isinstance(o, pd.Series):
            return {str(k): to_jsonable(v) for k, v in o.to_dict().items()}
        if isinstance(o, pd.Timestamp):
            return o.isoformat()
        try:
            if o is pd.NaT or (not isinstance(o, (list, tuple, dict, set)) and pd.isna(o)):
                return None
        except (TypeError, ValueError):
            pass
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        seq = sorted(o, key=str) if isinstance(o, (set, frozenset)) else o
        return [to_jsonable(x) for x in seq]
    if hasattr(o, "__dict__") and not isinstance(o, type):
        return {k: to_jsonable(v) for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


def dumps(o: Any, indent: int = 2) -> str:
    return json.dumps(to_jsonable(o), indent=indent, sort_keys=False, allow_nan=False)


# --------------------------------------------------------------------------- #
# atomic writes
# --------------------------------------------------------------------------- #
def _atomic(path: Path, write_fn, mode: str = "wb") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, mode) as fh:
            write_fn(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def atomic_write_bytes(path, data: bytes) -> Path:
    return _atomic(Path(path), lambda fh: fh.write(data), "wb")


def atomic_write_text(path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path, obj: Any) -> Path:
    return atomic_write_text(path, dumps(obj) + "\n")


def atomic_savez(path, **arrays) -> Path:
    """np.savez_compressed, atomically. String arrays are stored as fixed-width unicode
    (never as pickled objects), so the file loads with allow_pickle=False."""
    clean = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype == object:
            a = a.astype(str)
        clean[k] = a
    buf = _io.BytesIO()
    np.savez_compressed(buf, **clean)
    return atomic_write_bytes(path, buf.getvalue())


def atomic_torch_save(obj: Any, path) -> Path:
    import torch
    buf = _io.BytesIO()
    torch.save(obj, buf)
    return atomic_write_bytes(path, buf.getvalue())


def write_table(path, rows: Sequence[Dict] | Any, columns: Optional[Sequence[str]] = None) -> Path:
    """Write rows (list of dicts or a DataFrame) as CSV, atomically. An empty table is still
    written, with its header, so that a missing result is distinguishable from a crash.
    Paths ending in .gz are gzip-compressed."""
    import pandas as pd
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if df.empty and columns:
        df = pd.DataFrame(columns=list(columns))
    elif columns:
        extra = [c for c in df.columns if c not in columns]
        for c in columns:
            if c not in df.columns:
                df[c] = None
        df = df[list(columns) + extra]
    text = df.to_csv(index=False, quoting=csv.QUOTE_MINIMAL)
    path = Path(path)
    if path.suffix == ".gz":
        import gzip
        return atomic_write_bytes(path, gzip.compress(text.encode("utf-8"), mtime=0))
    return atomic_write_text(path, text)


def read_table(path):
    import pandas as pd
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype={"record": str, "patient": str, "seed": "Int64"})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


# --------------------------------------------------------------------------- #
# hashing and fingerprints
# --------------------------------------------------------------------------- #
def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fingerprint(obj: Any) -> str:
    """Stable SHA-256 of a JSON-serialisable description (keys sorted)."""
    return sha256_text(json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":")))


def append_log(path, line: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"[{stamp}] {line}\n")
        fh.flush()


def disk_free_gb(path) -> float:
    import shutil
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(str(p)).free / 1e9
