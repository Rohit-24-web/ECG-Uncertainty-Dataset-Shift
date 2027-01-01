"""Hash-checked access to the R1 code that R2 reuses.

R2 imports R1's preprocessing, feature, model and training code from r1_snapshot/ inside
this project, never from the workstation copy, so that the code that was tested here is the
code that runs there. The snapshot's files are listed with SHA-256 in
r1_snapshot/SNAPSHOT_SHA256.json; verify_snapshot() refuses a modified snapshot, and
compare_with_workstation() reports, file by file, whether the workstation's R1 source is
identical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional

from .io import sha256_file

SNAPSHOT = Path(__file__).resolve().parents[2] / "r1_snapshot"
MANIFEST = SNAPSHOT / "SNAPSHOT_SHA256.json"


class SnapshotError(RuntimeError):
    pass


def ensure_snapshot_on_path() -> Path:
    s = str(SNAPSHOT)
    if s not in sys.path:
        sys.path.insert(0, s)
    mod = sys.modules.get("src")
    if mod is not None and getattr(mod, "__file__", None):
        if not str(mod.__file__).startswith(s):
            raise SnapshotError(f"a different package named 'src' is already imported "
                                f"({mod.__file__}); run R2 in a fresh interpreter")
    return SNAPSHOT


def build_manifest() -> Dict[str, str]:
    files = sorted(p for p in SNAPSHOT.rglob("*")
                   if p.is_file() and p.name != MANIFEST.name and "__pycache__" not in p.parts)
    return {str(p.relative_to(SNAPSHOT)): sha256_file(p) for p in files}


def verify_snapshot() -> Dict:
    if not MANIFEST.exists():
        raise SnapshotError(f"{MANIFEST} is missing")
    want = json.loads(MANIFEST.read_text())["files"]
    have = build_manifest()
    missing = sorted(set(want) - set(have))
    changed = sorted(k for k in set(want) & set(have) if want[k] != have[k])
    extra = sorted(set(have) - set(want))
    rep = {"n_files": len(want), "missing": missing, "changed": changed, "extra": extra,
           "ok": not missing and not changed}
    if not rep["ok"]:
        raise SnapshotError(f"R1 snapshot does not match its manifest: missing={missing} "
                            f"changed={changed}")
    return rep


def compare_with_workstation(r1_source: Optional[Path]) -> Dict:
    """For every snapshot file, is the workstation's copy identical? (report only)."""
    want = json.loads(MANIFEST.read_text())["files"]
    out = {"r1_source": str(r1_source) if r1_source else None, "identical": [],
           "different": [], "absent": []}
    if not r1_source or not Path(r1_source).exists():
        out["status"] = "r1_source_not_found"
        return out
    for rel, h in want.items():
        if rel.startswith("configs/") or rel.startswith("src/") or rel.startswith("revision_r1/"):
            f = Path(r1_source) / rel
            if not f.exists():
                out["absent"].append(rel)
            elif sha256_file(f) == h:
                out["identical"].append(rel)
            else:
                out["different"].append(rel)
    out["status"] = "identical" if not out["different"] else "differs"
    return out
