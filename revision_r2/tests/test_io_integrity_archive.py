"""JSON conversion, atomic saving, empty tables, integrity primitives, archives, reports."""
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_r2.integrity import IntegrityError, assert_probabilities, scan_softmax_calls
from ecg_r2.io import (atomic_savez, atomic_write_json, atomic_write_text, read_table, to_jsonable,
                       write_table)


def test_json_serialisation_of_numpy_and_pandas(tmp_path):
    obj = {"i": np.int64(3), "f": np.float32(0.5), "nan": float("nan"), "arr": np.arange(3),
           "b": np.bool_(True), "ts": pd.Timestamp("2026-12-31"), "df": pd.DataFrame({"a": [1, 2]}),
           "s": pd.Series({"x": np.float64(1.5)}), "set": {3, 1}, "path": Path("/x"), "na": pd.NA}
    atomic_write_json(tmp_path / "o.json", obj)
    back = json.loads((tmp_path / "o.json").read_text())
    assert back["i"] == 3 and back["nan"] is None and back["arr"] == [0, 1, 2] and back["b"] is True
    assert back["df"] == [{"a": 1}, {"a": 2}] and back["set"] == [1, 3] and back["na"] is None


def test_atomic_write_keeps_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "r.json"
    atomic_write_text(p, "old")

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_text(p, "new")
    monkeypatch.undo()
    assert p.read_text() == "old"
    assert not [f for f in tmp_path.iterdir() if f.name.endswith(".tmp")]


def test_empty_table_has_header_and_savez_has_no_pickles(tmp_path):
    write_table(tmp_path / "e.csv", [], columns=["a", "b"])
    assert (tmp_path / "e.csv").read_text().strip() == "a,b"
    assert read_table(tmp_path / "e.csv").empty and read_table(tmp_path / "missing.csv").empty
    atomic_savez(tmp_path / "z.npz", ids=np.array(["a", "b"], dtype=object), x=np.ones(2))
    z = np.load(tmp_path / "z.npz", allow_pickle=False)
    assert z["ids"].tolist() == ["a", "b"]
    write_table(tmp_path / "g.csv.gz", [{"a": 1}])
    assert pd.read_csv(tmp_path / "g.csv.gz")["a"].tolist() == [1]


def test_probability_assertions():
    assert_probabilities(np.full((3, 4), 0.25))
    with pytest.raises(IntegrityError):
        assert_probabilities(np.full((3, 4), 0.3))
    with pytest.raises(IntegrityError):
        assert_probabilities(np.full((3, 3), 1 / 3))
    bad = np.full((2, 4), 0.25); bad[0, 0] = np.nan
    with pytest.raises(IntegrityError):
        assert_probabilities(bad)
    from ecg_r2.detectors import softmax_rows
    z = np.random.default_rng(0).normal(size=(5, 4)) * 10
    assert_probabilities(softmax_rows(z))
    with pytest.raises(ValueError):
        softmax_rows(z.ravel())


def test_softmax_scanner_flags_whole_array_softmax(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("from scipy.special import softmax\nimport torch\n"
                 "a = softmax(x)\nb = softmax(x, axis=1)\nc = torch.softmax(t, 1)\nd = torch.softmax(t)\n"
                 "def _softmax(z):\n    z = z - z.max(0)\n    return z / z.sum(0)\ne = _softmax(q)\n")
    res = scan_softmax_calls([f])
    flagged = sorted(r["line"] for r in res if not r["ok"])
    assert flagged == [3, 6, 10]
    root = Path(__file__).resolve().parents[1]
    code = list((root / "src").rglob("*.py")) + list((root / "r1_snapshot").rglob("*.py")) + \
        list((root / "experiments").glob("*.py"))
    res = scan_softmax_calls(code)
    assert res and all(r["ok"] for r in res), [r for r in res if not r["ok"]]


def test_safe_archive_and_tamper_detection(tmp_path):
    from ecg_r2.archive import safe_zip, verify_zip
    f = tmp_path / "a.txt"; f.write_text("x")
    with pytest.raises(ValueError):
        safe_zip(tmp_path / "bad.zip", [(f, "../evil.txt")], "P")
    info = safe_zip(tmp_path / "ok.zip", [(f, "dir/a.txt")], "P")
    assert info["n_files"] == 1 and verify_zip(tmp_path / "ok.zip")["ok"]
    with zipfile.ZipFile(tmp_path / "ok.zip") as z, zipfile.ZipFile(tmp_path / "t.zip", "w") as t:
        for n in z.namelist():
            t.writestr(n, b"tampered" if n.endswith("a.txt") else z.read(n))
    assert not verify_zip(tmp_path / "t.zip")["ok"]


def test_bundles_exclude_checkpoints(tmp_path):
    from ecg_r2.archive import build_bundles
    out = tmp_path / "o"
    (out / "tables").mkdir(parents=True); (out / "tables" / "r2_x.csv").write_text("a\n1\n")
    (out / "runs" / "r").mkdir(parents=True)
    (out / "runs" / "r" / "checkpoint.best.pt").write_bytes(b"0")
    (out / "runs" / "r" / "result.json").write_text("{}")
    (out / "predictions").mkdir(); np.savez(out / "predictions" / "p.npz", a=np.ones(1))
    proj = tmp_path / "proj"; proj.mkdir(); (proj / "run.py").write_text("print(1)")
    (proj / "SHA256SUMS.txt").write_text("0" * 64 + "  not_in_bundle.txt\n")   # nested manifest
    res = build_bundles(out, proj)
    names = zipfile.ZipFile(res["results_bundle"]["path"]).namelist()
    assert not any(n.endswith(".pt") for n in names)
    assert any(n.endswith("runs/r/result.json") for n in names)
    assert any("source_snapshot/revision_r2/run.py" in n for n in names)
    assert res["verify_results"]["ok"] and res["verify_predictions"]["ok"]


def test_reviewer_coverage_needs_real_runs_not_just_files(tmp_path):
    from ecg_r2.reporting import reviewer_coverage, to_latex
    out = tmp_path
    (out / "tables").mkdir()
    for f in ("r2_rr_context_comparisons.csv", "r2_significant_improvements.csv"):
        write_table(out / "tables" / f, [{"a": 1}])
    st = {"R2-E7 RR/context": {"status": "TESTED_SYNTHETIC", "data": "synthetic (smoke test)"}}
    txt = reviewer_coverage(out, st, {}, {"passed": True})
    sec = txt.split("## Comment 5")[1].split("## Comment 6")[0]
    assert "TESTED_SYNTHETIC" in sec and "COMPLETED_REAL_DATA" not in sec
    st = {"R2-E7 RR/context": {"status": "COMPLETED_REAL_DATA", "data": "real"}}
    sec = reviewer_coverage(out, st, {"summary": {"n_failed": 0}}, {}).split("## Comment 5")[1].split("## Comment 6")[0]
    assert "VALIDATED" in sec
    st = {"R2-E7 RR/context": {"status": "FAILED", "data": "real"}}
    sec = reviewer_coverage(out, st, {}, {}).split("## Comment 5")[1].split("## Comment 6")[0]
    assert "FAILED" in sec or "PARTIAL" in sec
    tex = to_latex(pd.DataFrame({"a_b": ["x%y"], "v": [0.12345]}), "Cap_1", "tab:x")
    assert r"a\_b" in tex and r"x\%y" in tex and "0.123" in tex


def test_notebook_cells_compile():
    import ast
    root = Path(__file__).resolve().parents[1]
    nbs = [root / "ecg_revision_r2_master.ipynb"] + list((root / "notebooks").glob("*.ipynb"))
    assert nbs[0].exists()
    n = 0
    for nb in nbs:
        d = json.loads(nb.read_text())
        for c in d["cells"]:
            if c["cell_type"] == "code":
                src = "".join(c["source"])
                lines = [l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))]
                ast.parse("\n".join(lines))
                n += 1
        assert any("run_r2" in "".join(c["source"]) for c in d["cells"])
    assert n >= 10
