"""Safe creation and verification of the R2 archives (nothing is uploaded anywhere)."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .io import atomic_write_text, sha256_file

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".git", "cache", "runs"}
EXCLUDE_SUFFIX = {".pt", ".pyc", ".tmp"}


def iter_files(root: Path, sub: str = "") -> Iterable[Tuple[Path, str]]:
    base = Path(root) / sub if sub else Path(root)
    if not base.exists():
        return
    for p in sorted(base.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        rel = p.relative_to(root)
        if set(rel.parts) & EXCLUDE_DIRS or p.suffix in EXCLUDE_SUFFIX or p.name.startswith(".") \
                or p.name.endswith(".none"):
            continue
        yield p, str(rel).replace(os.sep, "/")


def safe_zip(zip_path: Path, entries: List[Tuple[Path, str]], prefix: str) -> Dict:
    """Write entries (file, archive-relative name) under `prefix/` with a SHA-256 manifest.
    Refuses absolute or parent-relative names. Atomic (temp file + rename)."""
    zip_path = Path(zip_path)
    tmp = zip_path.with_suffix(".zip.tmp")
    manifest = []
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for f, name in entries:
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"unsafe archive name {name}")
            arc = f"{prefix}/{name}"
            z.write(f, arc)
            manifest.append(f"{sha256_file(f)}  {name}")
        z.writestr(f"{prefix}/SHA256SUMS.txt", "\n".join(manifest) + "\n")
    os.replace(tmp, zip_path)
    digest = sha256_file(zip_path)
    atomic_write_text(Path(str(zip_path) + ".sha256"), f"{digest}  {zip_path.name}\n")
    return {"path": str(zip_path), "n_files": len(manifest), "sha256": digest}


def verify_zip(zip_path: Path) -> Dict:
    """Test the archive's CRCs and every entry against its own SHA256SUMS.txt."""
    import hashlib
    bad, n = [], 0
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            return {"ok": False, "error": "CRC failure"}
        # the archive's own manifest is the top-level one (a source snapshot inside the
        # archive may carry its own SHA256SUMS.txt deeper down)
        sums = sorted((n_ for n_ in z.namelist() if n_.endswith("/SHA256SUMS.txt")),
                      key=lambda n_: n_.count("/"))
        if not sums or sums[0].count("/") != 1:
            return {"ok": False, "error": "no top-level SHA256SUMS.txt"}
        prefix = sums[0].rsplit("/", 1)[0]
        for line in z.read(sums[0]).decode().splitlines():
            h, name = line.split("  ", 1)
            n += 1
            if hashlib.sha256(z.read(f"{prefix}/{name}")).hexdigest() != h:
                bad.append(name)
        for name in z.namelist():
            if name.startswith("/") or ".." in Path(name).parts:
                bad.append(f"unsafe name {name}")
    return {"ok": not bad, "n_checked": n, "bad": bad}


def build_bundles(out: Path, project_root: Path) -> Dict:
    out = Path(out)
    res_entries = []
    for sub in ("tables", "figures", "logs"):
        res_entries += list(iter_files(out, sub))
    for f in ("r2_status.json",):
        if (out / f).exists():
            res_entries.append((out / f, f))
    # run metadata (fingerprints, logs, scalers) without checkpoints
    for p in sorted((out / "runs").glob("*/*.json")):
        res_entries.append((p, str(p.relative_to(out)).replace(os.sep, "/")))
    # the exact source that produced the results, and its test report
    for p, rel in iter_files(project_root):
        if rel.startswith(("tests/fixtures/",)) or rel.endswith(".zip"):
            continue
        res_entries.append((p, f"source_snapshot/revision_r2/{rel}"))
    results = safe_zip(out / "ECG_R2_RESULTS_BUNDLE.zip", res_entries, "ECG_R2_RESULTS_BUNDLE")
    pred_entries = list(iter_files(out, "predictions")) + list(iter_files(out, "scores"))
    tab = out / "tables"
    for name in ("r2_nested_cv_predictions.csv.gz", "r2_common_beat_manifest.csv.gz"):
        if (tab / name).exists():
            pred_entries.append((tab / name, f"tables/{name}"))
    preds = safe_zip(out / "ECG_R2_PREDICTIONS.zip", pred_entries, "ECG_R2_PREDICTIONS")
    return {"results_bundle": results, "predictions_bundle": preds,
            "verify_results": verify_zip(out / "ECG_R2_RESULTS_BUNDLE.zip"),
            "verify_predictions": verify_zip(out / "ECG_R2_PREDICTIONS.zip")}
