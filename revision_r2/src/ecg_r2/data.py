"""Locating datasets, patient registries and cached R2 extraction.

Datasets are found on disk only (R1's depth-limited discovery, then signature files); R2
never downloads unless data.allow_download is set. A missing database marks the experiments
that need it FAILED and leaves the others running.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .beats import Pipeline, RecordR2, extract_cached, record_length_s
from .constants import DS1, DS2, EXT_CAP
from .features import Bundle, build_bundle
from .patients import (PatientRegistry, read_incart_patients, verify_incart_mapping)
from .r1_resolver import ensure_snapshot_on_path

SIGNATURE = {"mitdb": ("100", "234"), "incart": ("I01", "I75"), "svdb": ("800", "894")}


class DatasetMissing(RuntimeError):
    pass


def _signature_search(root: Path, db: str, max_depth: int = 6) -> Optional[Path]:
    a, b = SIGNATURE[db]
    if not root.exists():
        return None
    for depth in range(0, max_depth + 1):
        pattern = "/".join(["*"] * depth + [f"{a}.hea"]) if depth else f"{a}.hea"
        for hea in sorted(root.glob(pattern)):
            d = hea.parent
            if (d / f"{a}.atr").exists() and ((d / f"{b}.hea").exists() or db == "svdb"):
                return d
    return None


def find_database(data_root: Path, db: str) -> Optional[Path]:
    ensure_snapshot_on_path()
    from src.data.annotated_sources import find_local
    d = None
    try:
        d = find_local(db, data_root, max_depth=6)
    except Exception:  # noqa: BLE001
        d = None
    if d is None:
        d = _signature_search(Path(data_root), db)
    return Path(d) if d else None


def list_records(d: Path) -> List[str]:
    ensure_snapshot_on_path()
    from src.data.annotated_sources import validate_directory
    good, _ = validate_directory(d)
    return sorted(good)


def find_ptbxl(data_root: Path) -> Optional[Dict]:
    """PTB-XL waveform folder and, if present, patient ids from ptbxl_database.csv."""
    for base in [data_root / "ptbxl", data_root]:
        if not base.exists():
            continue
        heas = []
        for depth in range(1, 6):
            heas = sorted(base.glob("/".join(["*"] * depth + ["*.hea"])))
            if heas:
                break
        if not heas:
            continue
        meta = sorted(base.rglob("ptbxl_database.csv"))
        rec2pat = {}
        if meta:
            import pandas as pd
            m = pd.read_csv(meta[0], usecols=lambda c: c in ("ecg_id", "patient_id",
                                                             "filename_hr", "filename_lr"))
            for _, row in m.iterrows():
                for col in ("filename_hr", "filename_lr"):
                    if col in row and isinstance(row[col], str):
                        rec2pat[Path(row[col]).name] = (str(int(row["patient_id"]))
                                                        if not np.isnan(row["patient_id"]) else None)
        return {"dir": str(heas[0].parent.parent if len({h.parent for h in heas}) > 1
                           else heas[0].parent),
                "records": [str(h.with_suffix("")) for h in heas],
                "metadata": str(meta[0]) if meta else None, "rec2pat": rec2pat}
    return None


class R2Data:
    """All databases, their patient registry and cached R2 beats."""

    def __init__(self, settings, cfg, cache_root: Optional[Path] = None):
        self.s, self.cfg = settings, cfg
        self.fs = float(cfg.representation.sampling_rate)
        self.dirs: Dict[str, Path] = {}
        self.records: Dict[str, List[str]] = {}
        self.reg = PatientRegistry()
        self.incart_rows: List[Dict] = []
        self.incart_report: Dict = {}
        self.ptbxl: Optional[Dict] = None
        self.cache_root = Path(cache_root or settings.paths.r2_outputs / "cache" / "beats")
        self._mem: Dict[Tuple, Dict[str, RecordR2]] = {}
        self.problems: Dict[str, str] = {}

    # ------------------------------------------------------------------ #
    def locate(self, require_mitdb: bool = True) -> Dict:
        root = self.s.paths.data_root
        for db in ("mitdb", "incart", "svdb"):
            d = find_database(root, db)
            if d is None:
                self.problems[db] = f"not found under {root}"
                continue
            recs = list_records(d)
            if db == "mitdb":
                recs = [r for r in recs if r.isdigit()]
            self.dirs[db], self.records[db] = d, recs
        if "mitdb" in self.dirs:
            missing = sorted(set(DS1 + DS2) - set(self.records["mitdb"]))
            if missing:
                self.problems["mitdb"] = f"DS-1/DS-2 records missing: {missing}"
            self.reg.add_mitdb(self.records["mitdb"])
        elif require_mitdb:
            raise DatasetMissing(f"raw MIT-BIH not found under {root}")
        if "incart" in self.dirs:
            try:
                self.incart_rows = read_incart_patients(self.dirs["incart"], self.records["incart"])
                self.incart_report = verify_incart_mapping(self.incart_rows, require_complete=False)
                self.reg.add_incart_rows(self.incart_rows)
            except Exception as exc:  # noqa: BLE001
                self.problems["incart"] = f"patient mapping failed: {exc}"
                del self.dirs["incart"]
        if "svdb" in self.dirs:
            self.reg.add_svdb(self.records["svdb"])
        try:
            self.ptbxl = find_ptbxl(root)
        except Exception as exc:  # noqa: BLE001
            self.problems["ptbxl"] = repr(exc)
            self.ptbxl = None
        if self.ptbxl is None:
            self.problems.setdefault("ptbxl", f"no PTB-XL waveforms under {root}")
        return self.summary()

    def summary(self) -> Dict:
        return {"directories": {k: str(v) for k, v in self.dirs.items()},
                "n_records": {k: len(v) for k, v in self.records.items()},
                "incart_mapping": self.incart_report,
                "ptbxl": None if self.ptbxl is None else
                {"dir": self.ptbxl["dir"], "n_records": len(self.ptbxl["records"]),
                 "metadata": self.ptbxl["metadata"],
                 "patient_ids_available": bool(self.ptbxl["rec2pat"])},
                "problems": self.problems}

    def has(self, db: str) -> bool:
        return db in self.dirs if db != "ptbxl" else self.ptbxl is not None

    def need(self, *dbs: str):
        miss = [d for d in dbs if not self.has(d)]
        if miss:
            raise DatasetMissing(f"needed database(s) unavailable: {miss}; "
                                 + "; ".join(f"{d}: {self.problems.get(d, '')}" for d in miss))

    def patient(self, db: str, record: str) -> str:
        return self.reg.patient(db, record)

    # ------------------------------------------------------------------ #
    def default_cap(self, db: str) -> Optional[int]:
        return None if db == "mitdb" else EXT_CAP

    def get(self, db: str, records: Sequence[str], pipe: Pipeline = Pipeline(),
            cap="default", segment_of=None) -> Dict[str, RecordR2]:
        """{record: RecordR2}. segment_of: optional {record: (start_s, end_s)}."""
        self.need(db)
        cap = self.default_cap(db) if cap == "default" else cap
        out = {}
        for r in records:
            seg = segment_of.get(r) if segment_of else None
            key = (db, r, pipe, cap, seg)
            if key not in self._mem:
                self._mem[key] = extract_cached(self.cache_root, self.dirs[db], db, r, self.cfg,
                                                pipe, cap, seg)
            if self._mem[key] is not None:
                out[r] = self._mem[key]
        return out

    def bundle(self, db: str, records: Sequence[str], feature_set: str,
               pipe: Pipeline = Pipeline(), use_subsample: Optional[bool] = None,
               segment_of=None, cap="default") -> Bundle:
        recs = self.get(db, records, pipe, cap=cap, segment_of=segment_of)
        if use_subsample is None:
            use_subsample = db != "mitdb"
        return build_bundle(recs, records, feature_set, self.patient, use_subsample)

    def length_s(self, db: str, record: str) -> float:
        return record_length_s(self.dirs[db], record)

    # ------------------------------------------------------------------ #
    def ptbxl_records(self) -> List[str]:
        if self.ptbxl is None:
            return []
        recs = self.ptbxl["records"]
        dcfg = self.s.extra.get("data", {})
        n = int(dcfg.get("ptbxl_max_records", 2000))
        rng = np.random.default_rng(int(dcfg.get("ptbxl_seed", 0)))
        if len(recs) > n:
            recs = [recs[i] for i in sorted(rng.choice(len(recs), n, replace=False))]
        return recs

    def ptbxl_bundle(self, feature_set: str, pipe: Pipeline) -> Tuple[Bundle, Dict]:
        """Detector-only PTB-XL beats through the common pipeline (labels = -1)."""
        from .beats import extract_cached as ec
        recs = self.ptbxl_records()
        cap = int(self.s.extra.get("data", {}).get("ptbxl_beats_per_record", 5))
        r2p = {}
        parts, stats = [], {"attempted": len(recs), "used": 0, "unusable": 0}
        from .features import record_inputs
        for full in recs:
            p = Path(full)
            name = p.name
            rec = ec(self.cache_root, p.parent, "ptbxl", name, self.cfg, pipe, cap, None,
                     labelled=False)
            if rec is None:
                stats["unusable"] += 1
                continue
            stats["used"] += 1
            pid = self.ptbxl["rec2pat"].get(name) if self.ptbxl["rec2pat"] else None
            r2p[name] = pid
            X = record_inputs(rec, feature_set)[rec.sub]
            n = len(X)
            parts.append(Bundle(X, np.full(n, -1, np.int64), rec.beat_ids()[rec.sub],
                                np.full(n, name), np.full(n, f"ptbxl_p{pid}" if pid else f"ptbxl_r{name}"),
                                np.full(n, "ptbxl")))
        self.reg.add_ptbxl(r2p)
        stats["grouping_unit"] = self.reg.grouping_unit("ptbxl")
        return Bundle.concat(parts), stats
