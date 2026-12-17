#!/usr/bin/env bash
# Revision round 1 (MAKE make-4730214): self-tests -> experiments -> results bundle.
# Normally started detached with start_revision_r1.sh. Writes ONLY under $R1_ROOT
# (default <outputs>/revision_r1) and the new bundle zip; earlier outputs are read-only.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done
export ECG_PROJECT_DIR="${ECG_PROJECT_DIR:-$HERE}"
export ECG_DATA_ROOT="${ECG_DATA_ROOT:-$BASE/data}"
export ECG_OUTPUT_ROOT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"
export R1_ROOT="${R1_ROOT:-$ECG_OUTPUT_ROOT/revision_r1}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
PY="${PYTHON:-python3}"
LOGS="$R1_ROOT/run_logs"; mkdir -p "$LOGS"
STATUS="$LOGS/STATUS"
status() { echo "$1  $(date '+%Y-%m-%d %H:%M:%S')  ${2:-}" | tee "$STATUS"; }
die() { status "FAILED" "$1"; exit 1; }

echo "== revision R1 | project $ECG_PROJECT_DIR | data $ECG_DATA_ROOT"
echo "== read-only outputs $ECG_OUTPUT_ROOT | new outputs $R1_ROOT"
status "RUNNING" "step 1/4 environment"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" \
  || die "torch not importable with $PY"
status "RUNNING" "step 2/4 self-tests (synthetic data)"
cd "$HERE"
$PY tests/test_r1.py > "$LOGS/test_r1_unit.log" 2>&1 || { tail -40 "$LOGS/test_r1_unit.log"; die "self-test test_r1 failed"; }
tail -2 "$LOGS/test_r1_unit.log"
status "RUNNING" "step 3/4 experiments (resumable)"
$PY -m revision_r1.run_r1 2>&1 | tee -a "$LOGS/run_r1.log"
RC=${PIPESTATUS[0]}
status "RUNNING" "step 4/4 bundle"
bash "$HERE/make_revision_bundle.sh" >> "$LOGS/bundle.log" 2>&1 || echo "bundle step failed - see $LOGS/bundle.log"
[ $RC -ne 0 ] && die "run_r1 exited with $RC - see $LOGS/run_r1.log"
RS=$(cat "$R1_ROOT/RUN_STATUS" 2>/dev/null || echo "UNKNOWN")
case "$RS" in
  DONE) status "DONE" "bundle: $ECG_OUTPUT_ROOT/ecg_results_bundle_revision.zip" ;;
  *)    status "DONE_WITH_GAPS" "$RS - re-run start_revision_r1.sh to resume" ;;
esac
