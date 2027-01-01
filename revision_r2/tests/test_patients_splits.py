"""Patient grouping, INCART mapping and partition, strict exclusion, leakage detection."""
import json

import numpy as np
import pytest

from conftest import FIX
from ecg_r2.constants import (DS1, DS2, INCART_EXPECTED_RECORD_COUNTS, INCART_PARTITION, VAL5)
from ecg_r2.patients import (PatientMappingError, PatientRegistry, incart_partition_records,
                             mitdb_patient, official_incart_map, parse_incart_header_patient,
                             parse_official_table, read_incart_patients, verify_incart_mapping)
from ecg_r2.splits import (LeakageError, assert_excluded, assert_patient_disjoint, cv_folds,
                           db_part, disjointness_rows, ds12, mit, nested_folds,
                           nested_isolation_check, swap)


def test_mitbih_201_202_grouped_and_nothing_else():
    assert mitdb_patient("201") == mitdb_patient("202")
    others = [mitdb_patient(r) for r in DS1 + DS2 if r not in ("201", "202")]
    assert len(set(others)) == len(others) == 42


def test_incart_header_parsing():
    assert parse_incart_header_patient(["<age>: 65 <sex>: F <diagnoses> CAD", "patient 1", "PVCs"]) == 1
    assert parse_incart_header_patient(["# Patient 14"]) == 14
    assert parse_incart_header_patient(["age 60", "no number here"]) is None
    with pytest.raises(PatientMappingError):
        parse_incart_header_patient(["patient 3", "patient 4"])


def test_official_mapping_and_partition_counts():
    m = official_incart_map()
    assert len(m) == 75 and len(set(m.values())) == 32
    part = incart_partition_records(m)
    assert {k: len(v) for k, v in part.items()} == INCART_EXPECTED_RECORD_COUNTS == {"train": 39, "val": 6, "test": 30}
    allp = INCART_PARTITION["train"] + INCART_PARTITION["val"] + INCART_PARTITION["test"]
    assert sorted(allp) == list(range(1, 33))
    assert not (set(part["train"]) & set(part["test"])) and not (set(part["val"]) & set(part["test"]))


def test_official_table_parser():
    txt = "1. Patient 1: I01, I02\n2. Patient 2: I03, I04, I05\n"
    assert parse_official_table(txt) == {"I01": 1, "I02": 1, "I03": 2, "I04": 2, "I05": 2}


def test_incart_headers_read_and_cross_checked(synth_root):
    d = synth_root / "physionet" / "incartdb"
    rows = read_incart_patients(d, [f"I{i:02d}" for i in range(1, 76)])
    rep = verify_incart_mapping(rows)
    assert rep["complete"] and rep["n_header_confirmed"] == 75


def test_header_disagreement_is_an_error(tmp_path):
    import wfdb
    from ecg_r2.synthetic import write_record
    write_record(tmp_path, "I01", 257.0, 10.0, np.random.default_rng(0), ["II", "V1"],
                 comments=["patient 2"])                 # official table: patient 1
    with pytest.raises(PatientMappingError):
        read_incart_patients(tmp_path, ["I01"])


def test_r1_incart_split_leakage_detected_from_real_r1_file():
    """The real R1 aggregation_split.json: 16 of 22 test patients seen in training/validation."""
    a = json.loads((FIX / "r1_aggregation_split.json").read_text())
    reg = PatientRegistry()
    reg.add_incart_official([f"I{i:02d}" for i in range(1, 76)])
    pt = set(reg.patients("incart", a["incart_test"]))
    ptr = set(reg.patients("incart", a["incart_train"]))
    pva = set(reg.patients("incart", a["incart_val"]))
    assert (len(a["incart_train"]), len(a["incart_val"]), len(a["incart_test"])) == (37, 3, 35)
    assert (len(ptr), len(pva), len(pt)) == (25, 2, 22)
    assert len(pt & ptr) == 15 and len(pt & pva) == 1 and len(pt & (ptr | pva)) == 16
    split = {"train": db_part("incart", a["incart_train"]), "test": db_part("incart", a["incart_test"])}
    with pytest.raises(LeakageError):
        assert_patient_disjoint("R1 E5", split, reg)


def test_strict_protocols_exclude_201_202_and_are_disjoint():
    reg = PatientRegistry()
    reg.add_mitdb(DS1 + DS2)
    with pytest.raises(LeakageError):                   # original R1 protocol: 201 val, 202 test
        assert_patient_disjoint("orig", ds12(strict=False), reg)
    s = ds12(strict=True)
    assert_excluded(s)
    assert_patient_disjoint("strict", s, reg)
    assert [r for _, r in s["val"]] == [r for r in VAL5 if r != "201"]
    assert len(s["test"]) == 21
    sw_r1 = json.loads((FIX / "r1_swap_split.json").read_text())
    assert "202" in sw_r1["train"] and "201" in sw_r1["test"]
    with pytest.raises(LeakageError):
        assert_patient_disjoint("swap orig", swap(sw_r1, strict=False), reg)
    sw = swap(sw_r1, strict=True)
    assert_excluded(sw)
    assert_patient_disjoint("swap strict", sw, reg)
    with pytest.raises(LeakageError):
        assert_excluded(ds12(strict=False))


def test_cv_and_nested_folds_isolated():
    recs = [r for r in DS1 if r != "201"]
    load = {r: (i * 7) % 11 for i, r in enumerate(recs)}
    folds = cv_folds(recs, load)
    assert sorted(sum((f["test"] for f in folds), [])) == sorted(recs)
    for f in folds:
        assert not (set(f["train"]) & set(f["test"])) and not (set(f["val"]) & set(f["test"]))
    nf = nested_folds(recs, load)
    rows = nested_isolation_check(nf)
    assert len(rows) == 5 and all(r["isolated"] for r in rows)
    for f in nf:
        for s in f["inner"]:
            assert not (set(s["train"]) | set(s["val"])) & set(f["test"])
    bad = [dict(nf[0], inner=[{"inner_fold": 0, "train": nf[0]["test"][:1], "val": []}])]
    with pytest.raises(AssertionError):
        nested_isolation_check(bad)
