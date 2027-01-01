#!/usr/bin/env python
"""Run the test suite and write TEST_REPORT.md from the actual JUnit results.

    python scripts/make_test_report.py [--fast] [--out TEST_REPORT.md] [--label TEXT]
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

NOT_TESTED = """## What these tests cannot show

* No real ECG data were available in the build environment. Every pipeline step ran on synthetic
  WFDB records and synthetic R1 artefacts (random-weight checkpoints, simulated prediction files
  with R1's naming and keys). The real R1 split files (aggregation_split.json, swap_split.json, CV
  folds), R1's hyper-parameter record, prediction/checkpoint indexes and R1's result tables were
  used as fixtures, so the INCART-overlap audit (16 of 22 test patients) and the Table 11 counts
  were verified on R1's real records.
* No GPU was available: AMP, CUDA out-of-memory handling and GPU batch sizing are implemented but
  were exercised only on CPU (AMP is disabled on CPU by R1's Trainer).
* tmux detachment, survival after SSH disconnect and reboot recovery must be confirmed on the
  workstation (start_background.sh, check_status.sh, resume_pipeline.sh).
* Real-data runtimes, the reproduction of the manuscript beat counts by R2's extraction, PTB-XL
  .mat packaging and the workstation's exact library versions (Python 3.10, PyTorch 2.6) are
  checked by the preflight audit and the integrity audit on the workstation.
"""


def run(sel: str, xml: Path) -> float:
    t0 = time.time()
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", f"--junitxml={xml}"]
    if sel:
        cmd += ["-m", sel]
    subprocess.run(cmd, cwd=ROOT)
    return time.time() - t0


def parse(xml: Path):
    rows = []
    root = ET.parse(xml).getroot()
    for tc in root.iter("testcase"):
        st = "passed"
        msg = ""
        for k in ("failure", "error", "skipped"):
            e = tc.find(k)
            if e is not None:
                st, msg = {"failure": "FAILED", "error": "ERROR", "skipped": "skipped"}[k], (e.get("message") or "")[:200]
        rows.append((tc.get("classname"), tc.get("name"), st, float(tc.get("time", 0)), msg))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "TEST_REPORT.md"))
    ap.add_argument("--label", default="build environment")
    a = ap.parse_args()
    xml = ROOT / ".test_results.xml"
    secs = run("not slow" if a.fast else "", xml)
    rows = parse(xml)
    xml.unlink(missing_ok=True)
    n_fail = sum(r[2] in ("FAILED", "ERROR") for r in rows)
    try:
        import torch
        tv = torch.__version__
    except Exception:  # noqa: BLE001
        tv = "missing"
    import numpy, pandas, scipy, sklearn, wfdb  # noqa: E401
    lines = ["# R2 test report", "",
             f"Run: {time.strftime('%Y-%m-%d %H:%M:%S')} in the {a.label}; {len(rows)} tests, "
             f"{n_fail} failed, {secs / 60:.1f} min.", "",
             f"Result: {'PASSED' if n_fail == 0 and rows else 'FAILED'}", "",
             f"Environment: Python {platform.python_version()} on {platform.platform()}; torch {tv} "
             f"(CPU); numpy {numpy.__version__}; pandas {pandas.__version__}; scipy {scipy.__version__}; "
             f"scikit-learn {sklearn.__version__}; wfdb {wfdb.__version__}.", "",
             "| Test file | Test | Result | Seconds |", "|---|---|---|---|"]
    for cls, name, st, t, msg in rows:
        lines.append(f"| {cls.split('.')[-1]} | {name} | {st}{(': ' + msg) if msg else ''} | {t:.1f} |")
    lines += ["", NOT_TESTED]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} tests, {n_fail} failed -> {a.out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
