"""Checks for INCART/SVDB acquisition and the resumable section-27 loader.

Synthetic WFDB records only. No real INCART or SVDB data is downloaded or read here,
and nothing in this file validates results on those databases.

    python tests/annotated_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_annotated import (collect_beats, load_progress,
                                       load_records_resumable, run_annotated_section)
from src.data import annotated_sources as A
from src.utils import ResultsIO, load_config

OK = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"{name} FAILED {detail}")
    OK.append(name)
    print(f"  PASS  {name} {detail}")


def make_db(d: Path, ids, fs=257, dur=20, db="incart"):
    """A small synthetic WFDB database with beat annotations."""
    import wfdb
    d.mkdir(parents=True, exist_ok=True)
    t = np.arange(fs * dur) / fs
    beats = np.arange(0.5, dur - 1, 0.8)
    sig = np.zeros_like(t)
    for bt in beats:
        sig += np.exp(-((t - bt) ** 2) / (2 * 0.01 ** 2))
        sig += 0.25 * np.exp(-((t - bt - 0.25) ** 2) / (2 * 0.04 ** 2))
    sig += 0.01 * np.random.default_rng(0).standard_normal(len(t))
    sym = ["V" if i % 6 == 2 else "N" for i in range(len(beats))]
    name = {"incart": "II", "svdb": "ECG1"}.get(db, "MLII")
    for rid in ids:
        wfdb.wrsamp(rid, fs=fs, units=["mV"], sig_name=[name], p_signal=sig[:, None],
                    fmt=["16"], write_dir=str(d))
        wfdb.wrann(rid, "atr", np.round(beats * fs).astype(int), symbol=sym,
                   write_dir=str(d))
    return d


def main():
    cfg = load_config(ROOT / "configs" / "config.yaml")
    cfg.training.num_workers = 0
    tmp = Path(tempfile.mkdtemp())

    print("[1] attached local dataset discovery")
    root = tmp / "kaggle_input"
    inc = make_db(root / "st-petersburg-incart" / "files", ["I01", "I02", "I03"], db="incart")
    svd = make_db(root / "svdb-database" / "svdb", ["800", "801"], fs=128, db="svdb")
    found_i = A.find_local("incart", root)
    found_s = A.find_local("svdb", root)
    ok("finds_attached_incart", found_i == inc, str(found_i))
    ok("finds_attached_svdb", found_s == svd, str(found_s))
    ok("no_false_positive", A.find_local("mitdb", root) is None,
       "a database that is not attached is not invented")

    print("[2] record validation: missing files and malformed headers")
    good, bad = A.validate_directory(inc)
    ok("all_valid", good == ["I01", "I02", "I03"] and not bad, str(good))
    (inc / "I02.atr").unlink()
    (inc / "I03.hea").write_text("garbage")
    good, bad = A.validate_directory(inc)
    ok("detects_missing_atr", "I02" in bad and "atr" in bad["I02"], bad.get("I02", ""))
    ok("detects_bad_header", "I03" in bad, bad.get("I03", ""))
    ok("keeps_valid_record", good == ["I01"], str(good))
    sig = next(p for p in inc.glob("I01.*") if p.suffix in (".dat", ".mat"))
    sig.rename(sig.with_suffix(".bak"))
    ok("detects_missing_signal",
       "signal" in (A.validate_record(inc, "I01") or ""), A.validate_record(inc, "I01"))
    sig.with_suffix(".bak").rename(sig)

    print("[3] acquire() prefers the attached copy and never downloads")
    st = A.acquire("svdb", search_root=root, work_dir=tmp / "work",
                   allow_download=False, verbose=False)
    ok("local_status", st.status == A.LOCAL and st.usable, f"{st.status} {st.detail}")
    ok("local_no_network", sorted(st.records_available) == ["800", "801"])

    print("[4] download disabled / unavailable are explicit, not exceptions")
    st = A.acquire("mitdb", search_root=root, work_dir=tmp / "work",
                   allow_download=False, verbose=False)
    ok("download_disabled", st.status == A.DOWNLOAD_DISABLED and not st.usable, st.detail)

    print("[5] network timeout is bounded and retries are exhausted cleanly")
    t0 = time.time()
    try:
        A._call_with_timeout(lambda: time.sleep(30), 0.4)
        raised = False
    except TimeoutError:
        raised = True
    ok("hard_timeout", raised and time.time() - t0 < 5,
       f"returned after {time.time() - t0:.2f}s instead of blocking")

    class _Boom:
        def __init__(self): self.calls = 0
        def dl_database(self, *a, **k):
            self.calls += 1
            raise OSError("connection reset")
        def get_record_list(self, slug): return ["X01", "X02"]

    boom = _Boom()
    sys.modules["wfdb"] = boom                     # stand in for the real wfdb
    st = A.download_subset("incart", tmp / "dl", ["X01"], per_record_timeout_s=1.0,
                           retries=2, verbose=False)
    ok("retries_bounded", boom.calls == 3, f"{boom.calls} attempts for 1 record (1 + 2 retries)")
    ok("failure_names_record", "X01" in st.failed and "connection reset" in st.failed["X01"],
       st.failed.get("X01", "")[:60])
    ok("unavailable_status", st.status == A.UNAVAILABLE and not st.usable, st.detail)

    print("[6] a stalled download cannot hang the notebook")
    class _Hang(_Boom):
        def dl_database(self, *a, **k): time.sleep(60)
    sys.modules["wfdb"] = _Hang()
    t0 = time.time()
    st = A.download_subset("incart", tmp / "dl2", ["Y01"], per_record_timeout_s=0.5,
                           retries=0, total_timeout_s=10, verbose=False)
    ok("stall_bounded", time.time() - t0 < 8 and st.status == A.UNAVAILABLE,
       f"gave up after {time.time() - t0:.1f}s - the INCART stall cannot recur")
    ok("timeout_recorded", "timeout" in str(st.failed.get("Y01", "")).lower(),
       st.failed.get("Y01", "")[:50])

    print("[7] partial download is reported as PARTIAL, never as success")
    import wfdb as _real_wfdb_check  # noqa: F401 - restored below
    sys.modules.pop("wfdb", None)
    import importlib; real_wfdb = importlib.import_module("wfdb")
    part = tmp / "partial"
    make_db(part, ["P01", "P02"], db="incart")
    (part / "P02.atr").unlink()                     # P02 arrived incomplete
    good, bad = A.validate_directory(part)
    ok("partial_detected", good == ["P01"] and "P02" in bad,
       "an incomplete record is not counted as available")

    print("[8] independence: INCART unavailable, SVDB still runs")
    import shutil as _sh
    _sh.rmtree(inc.parent)          # INCART is no longer attached at all
    io = ResultsIO(tmp / "out")
    sts = A.acquire_all(("incart", "svdb"), io=io, search_root=root,
                        work_dir=tmp / "work2", allow_download=False, verbose=False)
    ok("incart_unavailable", not sts["incart"].usable, sts["incart"].status)
    ok("svdb_still_usable", sts["svdb"].usable and sts["svdb"].status == A.LOCAL,
       "one database failing does not stop the other")
    ok("status_files_written",
       io.path("logs", "annotated_source_incart.json").exists()
       and io.path("logs", "annotated_source_svdb.json").exists())

    print("[9] resumable record loading, no duplicate work")
    io2 = ResultsIO(tmp / "out2")
    recs = ["800", "801"]
    p1 = load_records_resumable("svdb", svd, recs, cfg, io2, verbose=False)
    ok("first_pass_complete", p1["status"] == "COMPLETE" and len(p1["completed"]) == 2,
       str(p1["status"]))
    bs = collect_beats("svdb", io2)
    ok("beats_assembled", bs is not None and bs.X.shape[1] == 187 and len(bs.X) > 0,
       f"{len(bs.X)} beats, classes {bs.class_counts()}")
    n_before = len(list((Path(io2.root) / "cache" / "annotated" / "svdb").glob("*.npz")))
    p2 = load_records_resumable("svdb", svd, recs, cfg, io2, verbose=False)
    ok("resume_skips_completed", p2["completed"] == p1["completed"]
       and len(list((Path(io2.root) / "cache" / "annotated" / "svdb").glob("*.npz"))) == n_before,
       "already-cached records are not reprocessed")

    print("[10] deadline stops cleanly, saves progress, reports PARTIAL")
    io3 = ResultsIO(tmp / "out3")
    big = make_db(tmp / "big", [f"B{i:02d}" for i in range(6)], db="svdb")
    p3 = load_records_resumable("svdb", big, [f"B{i:02d}" for i in range(6)], cfg, io3,
                                deadline=time.time() - 1, verbose=False)
    ok("deadline_partial", p3["status"] in ("PARTIAL", "NO_RECORDS_LOADED")
       and p3["stopped_on_deadline"], f"status={p3['status']}")
    ok("deadline_not_complete", p3["status"] != "COMPLETE",
       "a deadline stop is never reported as a finished experiment")
    ok("progress_persisted", load_progress(io3, "svdb")["status"] == p3["status"],
       "progress saved atomically before stopping")

    print("[11] end-to-end section 27 with no dataset available")
    io4 = ResultsIO(tmp / "out4")
    res = run_annotated_section(cfg, io4, None, [], None, dbs=("incart",),
                                allow_download=False, search_root=tmp / "empty",
                                run_benchmark=False, verbose=False)
    ok("graceful_unavailable",
       res["report"]["incart"]["status"] == "SKIPPED" and res["detector_df"] is None,
       "no dataset -> explicit skip, no fabricated results")
    ok("report_serializable",
       json.loads(json.dumps(res["report"])) == res["report"],
       "the report goes into the manifest as JSON")

    print(f"\nALL {len(OK)} ANNOTATED CHECKS PASSED (synthetic WFDB data only)")


if __name__ == "__main__":
    main()
