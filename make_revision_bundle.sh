#!/usr/bin/env bash
# Builds <outputs>/ecg_results_bundle_revision.zip (never overwrites earlier bundles:
# an existing file of that name is kept and the new one gets a timestamp).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done
OUT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"; R1="${R1_ROOT:-$OUT/revision_r1}"
PY="${PYTHON:-python3}"
$PY - "$OUT" "$R1" <<'PYEOF'
import hashlib, sys, time, zipfile
from pathlib import Path
out, r1 = Path(sys.argv[1]), Path(sys.argv[2])
dst = out / "ecg_results_bundle_revision.zip"
if dst.exists():
    dst = out / f"ecg_results_bundle_revision_{time.strftime('%Y%m%d_%H%M%S')}.zip"
skip_dirs = {"checkpoints", "predictions", "cache", "e7"}
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for p in r1.rglob("*"):
        rel = p.relative_to(r1)
        if p.is_file() and not (set(rel.parts) & skip_dirs):
            z.write(p, Path("revision_r1") / rel)
    for p in (r1 / "e7").rglob("*"):
        rel = p.relative_to(r1)
        if p.is_file() and ("tables" in rel.parts or p.name.endswith("_result.json")):
            z.write(p, Path("revision_r1") / rel)
    ck = sorted((r1 / "checkpoints").glob("*.best.pt"))
    z.writestr("revision_r1/checkpoint_index.txt",
               "\n".join(f"{p.name}\t{p.stat().st_size}" for p in ck))
    pr = sorted((r1 / "predictions").glob("*.npz"))
    z.writestr("revision_r1/prediction_files_index.txt",
               "\n".join(f"{p.name}\t{p.stat().st_size}" for p in pr) +
               "\n# beat-level predictions stay on the workstation (release them with the code)")
with zipfile.ZipFile(dst) as z:
    bad = z.testzip()
    n = len(z.namelist())
h = hashlib.sha256(dst.read_bytes()).hexdigest()
(dst.parent / (dst.name + ".sha256")).write_text(f"{h}  {dst.name}\n")
print(f"bundle {dst} | {n} files | {dst.stat().st_size/1e6:.1f} MB | integrity {'OK' if bad is None else bad} | sha256 {h}")
PYEOF
