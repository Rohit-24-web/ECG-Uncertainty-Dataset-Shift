"""Patient identity of every record: the statistical cluster and the unit of every split.

MIT-BIH  each record is one subject, except records 201 and 202 (same subject; PhysioNet
         MIT-BIH directory). No other identity is inferred.
INCART   the patient number each WFDB header states ("# patient N"), cross-checked with the
         official PhysioNet table. Disagreement, or a header without a number that the
         official table cannot cover, is an error; nothing is guessed from neighbouring
         record numbers, age, sex, diagnosis or waveform similarity.
SVDB     no patient identifiers are published: the record is the cluster (disclosed in
         every table as grouping_unit = "record").
PTB-XL   patient_id from ptbxl_database.csv when present; otherwise the record (disclosed).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .constants import (INCART_N_PATIENTS, INCART_N_RECORDS, INCART_OFFICIAL_PATIENT_RECORDS,
                        INCART_OFFICIAL_SOURCE, INCART_PARTITION, MITBIH_SAME_SUBJECT)


class PatientMappingError(RuntimeError):
    pass


_PAT_RE = re.compile(r"^\s*patient\s*(?:no\.?|number|#)?\s*[:=]?\s*(\d+)\s*$", re.IGNORECASE)


def incart_record_name(i: int) -> str:
    return f"I{int(i):02d}"


def official_incart_map() -> Dict[str, int]:
    return {incart_record_name(r): p for p, recs in INCART_OFFICIAL_PATIENT_RECORDS.items()
            for r in recs}


def parse_incart_header_patient(comments: Sequence[str]) -> Optional[int]:
    """Patient number stated in an INCART header comment line ("patient 1")."""
    found = []
    for c in comments or []:
        for part in str(c).split("\n"):
            m = _PAT_RE.match(part.lstrip("#").strip())
            if m:
                found.append(int(m.group(1)))
    if len(set(found)) > 1:
        raise PatientMappingError(f"header states several patient numbers: {found}")
    return found[0] if found else None


def parse_official_table(text: str) -> Dict[str, int]:
    """Parse PhysioNet's files-patients-diagnoses.txt ("Patient 1: I01, I02" lines)."""
    out: Dict[str, int] = {}
    for line in text.splitlines():
        m = re.search(r"patient\s+(\d+)\s*[:,-]\s*(.+)$", line, re.IGNORECASE)
        if not m:
            continue
        p = int(m.group(1))
        for r in re.findall(r"I\d{2}", m.group(2)):
            if r in out and out[r] != p:
                raise PatientMappingError(f"{r} listed for patients {out[r]} and {p}")
            out[r] = p
    return out


def read_incart_patients(db_dir: Path, records: Sequence[str]) -> List[Dict]:
    """One row per record: header patient, official patient, agreement."""
    import wfdb
    official = official_incart_map()
    local_tables = list(Path(db_dir).glob("*patients*diagnoses*.txt")) if db_dir else []
    local = parse_official_table(local_tables[0].read_text(errors="replace")) if local_tables else {}
    rows = []
    for r in records:
        hdr_p = None
        err = None
        try:
            h = wfdb.rdheader(str(Path(db_dir) / r))
            hdr_p = parse_incart_header_patient(h.comments)
        except PatientMappingError:
            raise
        except Exception as exc:  # noqa: BLE001
            err = repr(exc)
        off_p = official.get(r)
        loc_p = local.get(r) if local else None
        if hdr_p is not None and off_p is not None and hdr_p != off_p:
            raise PatientMappingError(f"{r}: header says patient {hdr_p}, official table {off_p}")
        if loc_p is not None and off_p is not None and loc_p != off_p:
            raise PatientMappingError(f"{r}: local table says {loc_p}, official table {off_p}")
        pid = hdr_p if hdr_p is not None else off_p
        if pid is None:
            raise PatientMappingError(f"{r}: no patient number in header and not in the "
                                      "official table; identity will not be guessed")
        rows.append({"database": "incart", "record": r, "patient_number": int(pid),
                     "patient": f"incart_p{int(pid):02d}", "header_patient": hdr_p,
                     "official_patient": off_p, "local_table_patient": loc_p,
                     "source": ("header+official" if hdr_p is not None else "official_only"),
                     "header_error": err, "grouping_unit": "patient"})
    return rows


def verify_incart_mapping(rows: Sequence[Dict], require_complete: bool = True) -> Dict:
    recs = {r["record"] for r in rows}
    pats = {r["patient_number"] for r in rows}
    rep = {"n_records": len(recs), "n_patients": len(pats),
           "n_header_confirmed": sum(r["header_patient"] is not None for r in rows),
           "n_official_only": sum(r["header_patient"] is None for r in rows),
           "official_source": INCART_OFFICIAL_SOURCE}
    rep["complete"] = rep["n_records"] == INCART_N_RECORDS and rep["n_patients"] == INCART_N_PATIENTS
    if require_complete and not rep["complete"]:
        raise PatientMappingError(f"INCART mapping incomplete: {rep['n_records']} records, "
                                  f"{rep['n_patients']} patients (expected 75 / 32)")
    return rep


def mitdb_patient(record: str) -> str:
    return MITBIH_SAME_SUBJECT.get(str(record), f"mitdb_p{record}")


def svdb_patient(record: str) -> str:
    return f"svdb_r{record}"


class PatientRegistry:
    """record -> patient for every database, with the grouping unit disclosed."""

    def __init__(self):
        self._map: Dict[Tuple[str, str], str] = {}
        self._unit: Dict[str, str] = {"mitdb": "patient (201/202 grouped)",
                                      "incart": "patient", "svdb": "record",
                                      "ptbxl": "record"}

    def add_mitdb(self, records: Iterable[str]):
        for r in records:
            self._map[("mitdb", str(r))] = mitdb_patient(str(r))

    def add_incart_rows(self, rows: Iterable[Dict]):
        for row in rows:
            self._map[("incart", row["record"])] = row["patient"]

    def add_incart_official(self, records: Iterable[str]):
        """Only for synthetic tests and the original-leakage audit of R1 split files, where
        headers are not read; real runs use add_incart_rows (headers + cross-check)."""
        off = official_incart_map()
        for r in records:
            if r not in off:
                raise PatientMappingError(f"{r} not in the official INCART table")
            self._map[("incart", r)] = f"incart_p{off[r]:02d}"

    def add_svdb(self, records: Iterable[str]):
        for r in records:
            self._map[("svdb", str(r))] = svdb_patient(str(r))

    def add_ptbxl(self, record_to_patient: Dict[str, Optional[str]]):
        unit = "patient" if record_to_patient and all(v for v in record_to_patient.values()) \
            else "record"
        self._unit["ptbxl"] = unit
        for r, p in record_to_patient.items():
            self._map[("ptbxl", str(r))] = f"ptbxl_p{p}" if p else f"ptbxl_r{r}"

    def patient(self, db: str, record: str) -> str:
        try:
            return self._map[(db, str(record))]
        except KeyError as exc:
            raise PatientMappingError(f"no patient mapping for {db}/{record}") from exc

    def patients(self, db: str, records: Iterable[str]) -> List[str]:
        return [self.patient(db, r) for r in records]

    def grouping_unit(self, db: str) -> str:
        return self._unit.get(db, "record")

    def rows(self) -> List[Dict]:
        return [{"database": db, "record": r, "patient": p, "grouping_unit": self._unit.get(db)}
                for (db, r), p in sorted(self._map.items())]


def incart_partition_records(rows_or_map) -> Dict[str, List[str]]:
    """Records of the pre-specified INCART partition, from a header-verified mapping."""
    if isinstance(rows_or_map, dict):
        rec2p = rows_or_map
    else:
        rec2p = {r["record"]: r["patient_number"] for r in rows_or_map}
    out = {}
    for part, pats in INCART_PARTITION.items():
        out[part] = sorted(r for r, p in rec2p.items() if p in set(pats))
    return out
