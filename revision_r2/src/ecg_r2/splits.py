"""Every split of R2, with patient-disjointness enforced at construction.

A split is a dict of parts ("train", "val", "test", ...) whose values are lists of
(database, record) pairs. assert_patient_disjoint() raises LeakageError when two parts share
a patient (or a record); every experiment calls it before any model is fitted, and its report
is written to r2_patient_disjointness_report.csv.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .constants import DS1, DS2, STRICT_EXCLUDED_RECORDS, VAL5
from .patients import PatientRegistry

Part = List[Tuple[str, str]]


class LeakageError(AssertionError):
    pass


def mit(records: Iterable[str]) -> Part:
    return [("mitdb", str(r)) for r in records]


def db_part(db: str, records: Iterable[str]) -> Part:
    return [(db, str(r)) for r in records]


def records_of(part: Part, db: Optional[str] = None) -> List[str]:
    return [r for d, r in part if db is None or d == db]


# --------------------------------------------------------------------------- #
# MIT-BIH protocols
# --------------------------------------------------------------------------- #
def ds12(strict: bool) -> Dict[str, Part]:
    ex = set(STRICT_EXCLUDED_RECORDS) if strict else set()
    return {"train": mit(sorted(set(DS1) - set(VAL5) - ex)),
            "val": mit([r for r in VAL5 if r not in ex]),
            "test": mit([r for r in DS2 if r not in ex])}


def swap(r1_swap: Dict[str, List[str]], strict: bool) -> Dict[str, Part]:
    """R1's swapped protocol (train DS-2, test DS-1), from R1's own swap_split.json."""
    ex = set(STRICT_EXCLUDED_RECORDS) if strict else set()
    return {"train": mit([r for r in r1_swap["train"] if r not in ex]),
            "val": mit([r for r in r1_swap["val"] if r not in ex]),
            "test": mit([r for r in r1_swap["test"] if r not in ex])}


def deal_folds(records: Sequence[str], load: Dict[str, int], k: int) -> List[List[str]]:
    """R1's dealing rule: records ordered by descending S+F beat count (stable), dealt
    round-robin, so minority beats spread over folds. Uses labels of the records being
    split only (never DS-2)."""
    order = sorted(records, key=lambda r: -int(load.get(r, 0)))
    return [sorted(order[i::k]) for i in range(k)]


def cv_folds(records: Sequence[str], load: Dict[str, int], k: int = 5,
             n_val: int = 3, seed_base: int = 100) -> List[Dict[str, List[str]]]:
    """R1's DS-1 record-level CV (revision_r1.run_r1.cv_folds) on a given record list."""
    folds = deal_folds(records, load, k)
    out = []
    for i in range(k):
        rest = sorted(set(records) - set(folds[i]))
        rng = np.random.default_rng(seed_base + i)
        val = sorted(rng.choice(rest, n_val, replace=False).tolist())
        out.append({"fold": i, "test": sorted(folds[i]), "val": val,
                    "train": sorted(set(rest) - set(val))})
    return out


def nested_folds(records: Sequence[str], load: Dict[str, int], outer: int = 5,
                 inner: int = 3, n_es: int = 3) -> List[Dict]:
    """Nested patient-grouped CV. For each outer fold: the outer test records, the outer
    training records dealt into `inner` folds for the hyper-parameter search, and n_es
    early-stopping records drawn from the outer training records for the final refit."""
    out = []
    ofolds = deal_folds(records, load, outer)
    for i in range(outer):
        o_test = ofolds[i]
        o_train = sorted(set(records) - set(o_test))
        ifolds = deal_folds(o_train, load, inner)
        inner_splits = [{"inner_fold": j, "val": ifolds[j],
                         "train": sorted(set(o_train) - set(ifolds[j]))} for j in range(inner)]
        rng = np.random.default_rng(200 + i)
        es = sorted(rng.choice(o_train, n_es, replace=False).tolist())
        out.append({"outer_fold": i, "test": o_test, "train_all": o_train,
                    "inner": inner_splits, "refit_val": es,
                    "refit_train": sorted(set(o_train) - set(es))})
    return out


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def disjointness_rows(name: str, split: Dict[str, Part], reg: PatientRegistry) -> List[Dict]:
    parts = list(split)
    rows = []
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            pa = {(d, reg.patient(d, r)) for d, r in split[a]}
            pb = {(d, reg.patient(d, r)) for d, r in split[b]}
            ra, rb = set(split[a]), set(split[b])
            shared_p = sorted(p for _, p in (pa & pb))
            shared_r = sorted(f"{d}/{r}" for d, r in (ra & rb))
            rows.append({"split": name, "part_a": a, "part_b": b,
                         "n_records_a": len(ra), "n_records_b": len(rb),
                         "n_patients_a": len(pa), "n_patients_b": len(pb),
                         "shared_records": len(shared_r), "shared_patients": len(shared_p),
                         "shared_patient_ids": ";".join(shared_p),
                         "shared_record_ids": ";".join(shared_r),
                         "disjoint": not shared_p and not shared_r})
    return rows


def assert_patient_disjoint(name: str, split: Dict[str, Part], reg: PatientRegistry) -> List[Dict]:
    rows = disjointness_rows(name, split, reg)
    bad = [r for r in rows if not r["disjoint"]]
    if bad:
        msg = "; ".join(f"{r['part_a']}/{r['part_b']}: patients {r['shared_patient_ids']} "
                        f"records {r['shared_record_ids']}" for r in bad)
        raise LeakageError(f"split {name} is not patient-disjoint: {msg}")
    return rows


def assert_excluded(split: Dict[str, Part], records: Sequence[str] = STRICT_EXCLUDED_RECORDS,
                    db: str = "mitdb"):
    hits = [(p, r) for p, part in split.items() for d, r in part if d == db and r in records]
    if hits:
        raise LeakageError(f"excluded records present: {hits}")


def nested_isolation_check(folds: List[Dict]) -> List[Dict]:
    """Rows proving outer-test isolation of every inner and refit set."""
    rows = []
    for f in folds:
        t = set(f["test"])
        for s in f["inner"]:
            assert not (set(s["train"]) & set(s["val"])), "inner train/val overlap"
            assert not ((set(s["train"]) | set(s["val"])) & t), "inner set touches outer test"
        assert not (set(f["refit_train"]) & set(f["refit_val"])), "refit train/val overlap"
        assert not ((set(f["refit_train"]) | set(f["refit_val"])) & t), "refit touches test"
        assert set(f["train_all"]) | t == set(f["train_all"]) | set(f["test"])
        rows.append({"outer_fold": f["outer_fold"], "n_test": len(t),
                     "n_train_all": len(f["train_all"]),
                     "inner_val_sizes": [len(s["val"]) for s in f["inner"]],
                     "refit_val": f["refit_val"], "isolated": True})
    tests = [set(f["test"]) for f in folds]
    for i in range(len(tests)):
        for j in range(i + 1, len(tests)):
            assert not (tests[i] & tests[j]), "outer test folds overlap"
    return rows
