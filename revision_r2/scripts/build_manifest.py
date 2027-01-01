#!/usr/bin/env python
"""Write FILE_MANIFEST.csv and SHA256SUMS.txt for the project folder (excluding caches).
Check later with:  sha256sum -c SHA256SUMS.txt"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git"}
SKIP = {"SHA256SUMS.txt", "FILE_MANIFEST.csv"}


def category(rel: str) -> str:
    for prefix, cat in (("src/", "R2 library"), ("experiments/", "R2 experiment"),
                        ("tests/fixtures/", "test fixture (real R1 records/tables)"),
                        ("tests/", "test"), ("r1_snapshot/", "R1 code snapshot (hash-checked)"),
                        ("configs/", "configuration"), ("scripts/", "helper script"),
                        ("notebooks/", "notebook")):
        if rel.startswith(prefix):
            return cat
    if rel.endswith(".sh"):
        return "shell script"
    if rel.endswith(".md"):
        return "documentation"
    return "project file"


def main():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)
                   and p.name not in SKIP and not p.name.endswith((".pyc", ".tmp")) and p.name != ".test_results.xml")
    rows, sums = [], []
    for p in files:
        rel = str(p.relative_to(ROOT))
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append({"path": rel, "bytes": p.stat().st_size, "sha256": h, "category": category(rel)})
        sums.append(f"{h}  {rel}")
    with open(ROOT / "FILE_MANIFEST.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "bytes", "sha256", "category"])
        w.writeheader()
        w.writerows(rows)
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    print(f"{len(rows)} files")


if __name__ == "__main__":
    main()
