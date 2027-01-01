#!/usr/bin/env bash
# Tests and integrity audit.   bash verify_results.sh          fast tests + verify mode
#                              bash verify_results.sh --full   also the end-to-end synthetic pipeline
set -uo pipefail
source "$(dirname "$0")/scripts/common.sh"
cd "$R2_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
if [ "${1:-}" = "--full" ]; then SEL=""; else SEL="-m not slow"; fi
"$PY" -m pytest $SEL -q --junitxml="$R2_OUTPUT_ROOT/logs/r2_pytest_$STAMP.xml" 2>&1 | tee "$R2_OUTPUT_ROOT/logs/r2_pytest_$STAMP.txt"
RC=${PIPESTATUS[0]}
echo "pytest exit code: $RC"
if [ -f "$R2_OUTPUT_ROOT/r2_status.json" ]; then "$PY" run_r2.py --mode verify; fi
exit $RC
