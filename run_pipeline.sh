#!/usr/bin/env bash
# Runs the whole project headless on a Linux machine (no Kaggle).
#   foreground : bash run_pipeline.sh
#   background : bash start_background.sh      <- survives SSH logout / laptop shutdown
#
# Steps: environment check -> install only missing packages -> self-tests on synthetic
# data -> execute ecg_master_notebook.ipynb with papermill (outputs saved after every
# cell) -> reviewer coverage report -> ecg_results.zip.
# Everything is resumable: re-running skips finished training runs, finished detector
# rows and cached INCART/SVDB records.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Base folder = first ancestor that has a data/ folder (e.g. ~/ECG_Project).
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done

export ECG_PROJECT_DIR="${ECG_PROJECT_DIR:-$HERE}"
export ECG_DATA_ROOT="${ECG_DATA_ROOT:-$BASE/data}"
export ECG_OUTPUT_ROOT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"
export ECG_PREVIOUS_RESULTS="${ECG_PREVIOUS_RESULTS:-$BASE/previous_results}"
export ECG_FULL_RUN="${ECG_FULL_RUN:-1}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
PY="${PYTHON:-python3}"

RUN_DIR="$ECG_OUTPUT_ROOT/run_logs"
mkdir -p "$RUN_DIR"
STATUS="$RUN_DIR/STATUS"
STAMP="$(date +%Y%m%d_%H%M%S)"
EXECUTED="$ECG_OUTPUT_ROOT/executed_notebook_${STAMP}.ipynb"

status() { echo "$1  $(date '+%Y-%m-%d %H:%M:%S')  ${2:-}" | tee "$STATUS"; }
die()    { status "FAILED" "$1"; echo "*** FAILED: $1 - see $RUN_DIR"; exit 1; }

echo "=============================================================="
echo " ECG pipeline  $STAMP"
echo " project : $ECG_PROJECT_DIR ($(cat "$HERE/PROJECT_VERSION" 2>/dev/null))"
echo " data    : $ECG_DATA_ROOT"
echo " outputs : $ECG_OUTPUT_ROOT"
echo " previous: $ECG_PREVIOUS_RESULTS"
echo " python  : $($PY -c 'import sys; print(sys.executable, sys.version.split()[0])')"
echo "=============================================================="

status "RUNNING" "step 1/5 environment check"
[ -d "$ECG_DATA_ROOT" ] || die "data folder $ECG_DATA_ROOT not found (set ECG_DATA_ROOT)"
$PY - <<'PYEOF' || die "torch is not importable in this python - activate the right env or set PYTHON=/path/to/python"
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
PYEOF
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

status "RUNNING" "step 2/5 installing missing packages"
# Install only what is missing - never reinstall torch over a working CUDA build.
MISSING=$($PY - <<'PYEOF'
import importlib.util as u
need = {"numpy":"numpy","scipy":"scipy","pandas":"pandas","sklearn":"scikit-learn",
        "matplotlib":"matplotlib","yaml":"PyYAML","wfdb":"wfdb","pywt":"PyWavelets",
        "papermill":"papermill","ipykernel":"ipykernel","nbformat":"nbformat"}
print(" ".join(p for m, p in need.items() if u.find_spec(m) is None))
PYEOF
)
if [ -n "$MISSING" ]; then
  echo "installing: $MISSING"
  $PY -m pip install -q $MISSING || $PY -m pip install -q --user $MISSING \
    || die "pip install failed for: $MISSING"
fi
KERNEL="ecg-pipeline"
$PY -m ipykernel install --user --name "$KERNEL" --display-name "ECG pipeline" >/dev/null \
  || die "could not register a Jupyter kernel for $PY"

status "RUNNING" "step 3/5 self-tests (synthetic data)"
cd "$HERE"
for t in sanity_check revision_check part2_check restore_check annotated_check extra_check round2_check round3_check; do
  [ -f "tests/$t.py" ] || continue
  echo "--- tests/$t.py"
  $PY "tests/$t.py" > "$RUN_DIR/test_${t}.log" 2>&1 || { tail -30 "$RUN_DIR/test_${t}.log"; die "self-test $t failed"; }
  tail -3 "$RUN_DIR/test_${t}.log"
done

status "RUNNING" "step 4/5 notebook (training is skipped where checkpoints exist)"
$PY -m papermill "$HERE/ecg_master_notebook.ipynb" "$EXECUTED" \
    -k "$KERNEL" --cwd "$HERE" --log-output --progress-bar \
    --request-save-on-cell-execute --autosave-cell-every 60
NB_RC=$?
ln -sf "$EXECUTED" "$ECG_OUTPUT_ROOT/executed_notebook_latest.ipynb"

status "RUNNING" "step 5/5 coverage report and archive"
$PY -m experiments.coverage "$ECG_OUTPUT_ROOT" > "$RUN_DIR/coverage_stdout.txt" 2>&1
$PY - "$ECG_OUTPUT_ROOT" "$EXECUTED" <<'PYEOF'
# Small bundle to download: tables, statistics, logs, figures, coverage report, executed
# notebook. Checkpoints (*.pt) and prediction arrays (*.npz) stay on the server.
import sys, zipfile
from pathlib import Path
out, nb = Path(sys.argv[1]), Path(sys.argv[2])
dst = out / "ecg_results_bundle.zip"
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list((out / "results").rglob("*")) + list((out / "run_logs").rglob("*")):
        if p.is_file() and p.suffix not in (".pt", ".npz") and p.name != "pipeline.pid":
            z.write(p, p.relative_to(out))
    for p in (out / "REVIEWER_COVERAGE.md", nb):
        if p.exists():
            z.write(p, p.name)
print("bundle:", dst, f"{dst.stat().st_size/1e6:.1f} MB")
PYEOF
if [ $NB_RC -ne 0 ]; then
  die "notebook stopped with an error (exit $NB_RC). Executed notebook with the error: $EXECUTED"
fi
# Part III sections record their own status; a FAILED one does not stop the notebook,
# so surface it here instead of reporting a clean DONE.
FAILED_SECTIONS=$($PY - "$ECG_OUTPUT_ROOT" <<'PYEOF2'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "results" / "logs" / "round2_sections.json"
st = json.loads(p.read_text()) if p.exists() else {}
print(" ".join(k for k, v in st.items() if v.get("status") in ("FAILED", "PARTIAL", "RUNNING")))
PYEOF2
)
if [ -n "$FAILED_SECTIONS" ]; then
  status "DONE_WITH_GAPS" "not complete: $FAILED_SECTIONS - see REVIEWER_COVERAGE.md; re-run start_background.sh to resume"
  exit 0
fi
status "DONE" "results: $ECG_OUTPUT_ROOT/ecg_results_bundle.zip"
echo "Reviewer coverage: $ECG_OUTPUT_ROOT/REVIEWER_COVERAGE.md"
