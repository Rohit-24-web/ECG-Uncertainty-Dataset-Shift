"""Protocol freeze, patient mapping, original-leakage audit and corrected splits.

r2_frozen_protocol.json / r2_protocol_sha256.txt are written once, BEFORE any R2 model is
trained. On later runs the hash is recomputed and the run refuses to continue if the
protocol changed (start a new output root deliberately instead).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from ecg_r2 import VERSION, bootstrap, constants as C, metrics
from ecg_r2.io import atomic_write_json, atomic_write_text, fingerprint, sha256_text, write_table
from ecg_r2.patients import PatientRegistry, incart_partition_records, official_incart_map
from ecg_r2.splits import (assert_excluded, assert_patient_disjoint, cv_folds, db_part,
                           disjointness_rows, ds12, mit, nested_folds, nested_isolation_check,
                           swap)

from .common import Ctx


class ProtocolChanged(RuntimeError):
    pass


def protocol_dict(ctx: Ctx) -> Dict:
    s = ctx.settings
    return {
        "version": VERSION,
        "mitbih": {"DS1": C.DS1, "DS2": C.DS2, "VAL5": C.VAL5,
                   "same_subject": C.MITBIH_SAME_SUBJECT, "strict_excluded": C.STRICT_EXCLUDED_RECORDS},
        "incart": {"partition_patients": C.INCART_PARTITION,
                   "expected_record_counts": C.INCART_EXPECTED_RECORD_COUNTS,
                   "official_mapping_source": C.INCART_OFFICIAL_SOURCE},
        "arms": {k: list(v) for k, v in C.ARMS.items()}, "priority_arms": C.PRIORITY_ARMS,
        "e7_comparisons": C.E7_COMPARISONS, "extra_comparisons": C.EXTRA_COMPARISONS,
        "multiplicity": "Holm within each (protocol, evaluation set) family of comparisons",
        "preprocessing_variants": C.PREPROCESSING_VARIANTS, "detectors": C.DETECTORS,
        "peak_tolerance_s": C.PEAK_TOLERANCE_S, "ext_cap": C.EXT_CAP,
        "nested_cv": {"outer": C.NESTED_OUTER_FOLDS, "inner": C.NESTED_INNER_FOLDS,
                      "search_space": C.NESTED_SEARCH_SPACE,
                      "selection": "highest mean inner-validation macro-F1; ties -> first config",
                      "inner_early_stopping": "on the inner validation fold (documented)",
                      "refit_early_stopping": "3 records drawn from the outer training records"},
        "e4": {"train_fraction": C.E4_TRAIN_FRACTION, "guard_s": C.E4_GUARD_S,
               "eval_fraction": C.E4_EVAL_FRACTION, "split_b_seed": C.E4_SPLIT_B_SEED},
        "seeds": {"main": s.seeds_main, "cv": s.seeds_cv, "aux": s.seeds_aux},
        "bootstrap": {"n_boot": s.n_boot, "ci_level": s.ci_level, "seed": s.bootstrap_seed,
                      "primary": "seed-conditional patient-cluster percentile interval",
                      "secondary": "hierarchical (patients and seeds)",
                      "test": "bootstrap null-shift two-sided test (Hall & Wilson 1991)",
                      "estimands": bootstrap.ESTIMANDS,
                      "missing_class_convention": inspect.getdoc(metrics).split("Missing-class")[1][:900]},
        "code_hashes": {m.__name__: sha256_text(inspect.getsource(m))
                        for m in (bootstrap, metrics)},
    }


def freeze(ctx: Ctx) -> Dict:
    p = ctx.tables("r2_frozen_protocol.json")
    cur = protocol_dict(ctx)
    h = fingerprint(cur)
    if p.exists():
        old = json.loads(p.read_text())
        if old["sha256"] != h and not ctx.settings.smoke:
            raise ProtocolChanged(
                "r2_frozen_protocol.json differs from this code's protocol. The R2 protocol is "
                "frozen; restore the original code/config or use a new R2_OUTPUT_ROOT on purpose. "
                f"stored {old['sha256'][:12]} vs now {h[:12]}")
        if old["sha256"] == h:
            return {"frozen_at": old["frozen_at"], "sha256": h, "changed": False}
    import time
    atomic_write_json(p, {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": h,
                          "protocol": cur})
    atomic_write_text(ctx.tables("r2_protocol_sha256.txt"), f"{h}  r2_frozen_protocol.json\n")
    return {"sha256": h, "changed": True}


# --------------------------------------------------------------------------- #
def mitdb_load(ctx: Ctx, records) -> Dict[str, int]:
    """S+F beat count per record (R1's fold-dealing key), from the records' own labels."""
    recs = ctx.data.get("mitdb", list(records))
    return {r: int(((v.y == 1) | (v.y == 3)).sum()) for r, v in recs.items()}


MANUSCRIPT_COUNTS_NSVF = {"DS1_train": [36433, 697, 3337, 409], "DS1_val": [9425, 247, 451, 6],
                          "DS2": [44245, 1837, 3221, 388]}


def class_counts_check(ctx: Ctx) -> Dict:
    """R2's annotated-peak extraction must reproduce the manuscript's beat counts (R1 checked
    the same numbers in data_integrity.json)."""
    from ecg_r2.constants import STRICT_EXCLUDED_RECORDS
    parts = {"DS1_train": sorted(set(C.DS1) - set(C.VAL5)), "DS1_val": C.VAL5, "DS2": C.DS2}
    out = {}
    for name, recs in parts.items():
        got = ctx.data.get("mitdb", recs)
        y = np.concatenate([got[r].y for r in recs if r in got]) if got else np.zeros(0, int)
        out[name] = np.bincount(y[y < 4], minlength=4)[:4].tolist()
    return {"r2_counts_NSVF": out, "manuscript_counts_NSVF": MANUSCRIPT_COUNTS_NSVF,
            "match": out == MANUSCRIPT_COUNTS_NSVF,
            "note": "expected to match on the real MIT-BIH data; synthetic data cannot match"}


def r1_swap_split(ctx: Ctx) -> Dict:
    f = ctx.r1_root() / "swap_split.json"
    if f.exists():
        return json.loads(f.read_text())
    # R1's own algorithm (revision_r1.run_r1.swap_split), reproduced on the same labels
    recs = ctx.data.get("mitdb", C.DS2)
    rng = np.random.default_rng(7)
    tot = sum(np.bincount(recs[r].y, minlength=5) for r in C.DS2)
    for _ in range(5000):
        val = sorted(rng.choice(C.DS2, 5, replace=False).tolist())
        c = sum(np.bincount(recs[r].y, minlength=5) for r in val)
        if all(c[i] >= 20 for i in (0, 1, 2)) and all(
                tot[i] == 0 or (tot[i] - c[i]) / tot[i] >= 0.6 for i in range(4)):
            break
    return {"train": sorted(set(C.DS2) - set(val)), "val": val, "test": list(C.DS1),
            "_source": "recomputed with R1's algorithm (swap_split.json not found)"}


def original_leakage_audit(ctx: Ctx, reg: PatientRegistry) -> List[Dict]:
    """Patient overlap in every R1 protocol, from R1's own split records."""
    rows: List[Dict] = []
    r1 = ctx.r1_root()

    def add(name, split, note):
        for r in disjointness_rows(name, split, reg):
            r["note"] = note
            rows.append(r)

    add("R1 E2 DS-1 -> DS-2", ds12(strict=False), "201 in validation, 202 in test (same subject)")
    sw = r1_swap_split(ctx)
    add("R1 E3 swap DS-2 -> DS-1", {k: mit(sw[k]) for k in ("train", "val", "test")},
        "202 in training, 201 in test")
    cvf = r1 / "data_integrity.json"
    if cvf.exists():
        for f in json.loads(cvf.read_text()).get("cv_folds", []):
            add(f"R1 E1 CV fold {f['fold']}", {k: mit(f[k]) for k in ("train", "val", "test")},
                "within DS-1 (202 absent): patient-disjoint; 201 retained")
    agg = r1 / "aggregation_split.json"
    if agg.exists():
        a = json.loads(agg.read_text())
        base = ds12(strict=False)
        split = {"train": base["train"] + db_part("incart", a["incart_train"]),
                 "val": base["val"] + db_part("incart", a["incart_val"]),
                 "test_ds2": base["test"], "test_incart": db_part("incart", a["incart_test"])}
        add("R1 E5 aggregation", split, "record-level INCART split (superseded by R2-E2)")
    add("R1 E6 shift ladder reference", {"model_val": mit(C.VAL5), "reference_ds2": mit(C.DS2)},
        "reference set DS-2 contains 202; model validated on 201")
    return rows


def build(ctx: Ctx) -> Dict:
    """Patient mapping, original leakage audit, corrected splits, disjointness report."""
    reg = ctx.data.reg
    if not ctx.data.has("incart"):
        # the leakage audit of R1's INCART records still needs patients: official table only
        reg.add_incart_official([f"I{i:02d}" for i in range(1, 76)])
    mapping = []
    inc = {r["record"]: r for r in ctx.data.incart_rows}
    for row in reg.rows():
        extra = inc.get(row["record"], {}) if row["database"] == "incart" else {}
        mapping.append({**row, **{k: extra.get(k) for k in ("patient_number", "header_patient",
                                                            "official_patient", "source")}})
    write_table(ctx.tables("r2_patient_mapping.csv"), mapping)
    leak = original_leakage_audit(ctx, reg)
    write_table(ctx.tables("r2_original_leakage_audit.csv"), leak)

    manifest, disj = {}, []
    s12 = ds12(strict=True)
    assert_excluded(s12)
    disj += assert_patient_disjoint("R2 strict DS-1 -> DS-2", s12, reg)
    manifest["strict_ds12"] = s12
    sw = swap(r1_swap_split(ctx), strict=True)
    assert_excluded(sw)
    disj += assert_patient_disjoint("R2 strict swap DS-2 -> DS-1", sw, reg)
    manifest["strict_swap"] = sw
    ds1s = [r for r in C.DS1 if r not in C.STRICT_EXCLUDED_RECORDS]
    load = mitdb_load(ctx, ds1s)
    folds = cv_folds(ds1s, load)
    for f in folds:
        sp = {k: mit(f[k]) for k in ("train", "val", "test")}
        assert_excluded(sp)
        disj += assert_patient_disjoint(f"R2 strict CV fold {f['fold']}", sp, reg)
    manifest["strict_cv_folds"] = folds
    nf = nested_folds(ds1s, load, C.NESTED_OUTER_FOLDS, C.NESTED_INNER_FOLDS)
    nested_isolation_check(nf)
    manifest["nested_cv_folds"] = nf
    if ctx.data.has("incart"):
        part = incart_partition_records(ctx.data.incart_rows)
        counts = {k: len(v) for k, v in part.items()}
        manifest["incart_partition_records"] = part
        manifest["incart_partition_counts"] = counts
        manifest["incart_counts_match_expected"] = counts == C.INCART_EXPECTED_RECORD_COUNTS
        agg = {"train": s12["train"] + db_part("incart", part["train"]),
               "val": s12["val"] + db_part("incart", part["val"]),
               "test_incart": db_part("incart", part["test"]), "test_ds2": s12["test"]}
        if ctx.data.has("svdb"):
            agg["test_svdb"] = db_part("svdb", ctx.data.records["svdb"])
        disj += assert_patient_disjoint("R2 E2 patient-disjoint aggregation", agg, reg)
        manifest["incart_aggregation"] = agg
    write_table(ctx.tables("r2_patient_disjointness_report.csv"), disj)
    manifest["mitdb_load_SplusF"] = load
    manifest["class_counts_check"] = class_counts_check(ctx)
    atomic_write_json(ctx.tables("r2_corrected_split_manifest.json"), manifest)
    ctx.memo.update({"strict_ds12": s12, "strict_swap": sw, "strict_cv": folds,
                     "nested": nf, "mitdb_load": load, "r1_swap": r1_swap_split(ctx)})
    n_bad = sum(not r["disjoint"] for r in leak)
    return {"r1_protocols_with_overlap": n_bad, "corrected_splits_disjoint": True}


def run(ctx: Ctx) -> Dict:
    fz = freeze(ctx)
    out = build(ctx)
    out["protocol_sha256"] = fz["sha256"]
    return out
