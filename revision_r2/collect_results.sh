#!/usr/bin/env bash
# Build reports, figures and the two archives, verify them, print their paths and SHA-256.
set -euo pipefail
source "$(dirname "$0")/scripts/common.sh"
cd "$R2_DIR"
"$PY" run_r2.py --mode package
for z in ECG_R2_RESULTS_BUNDLE.zip ECG_R2_PREDICTIONS.zip; do
  [ -f "$R2_OUTPUT_ROOT/$z" ] && echo "$R2_OUTPUT_ROOT/$z  $(cut -d' ' -f1 "$R2_OUTPUT_ROOT/$z.sha256")"
done
echo "reports: $R2_OUTPUT_ROOT/tables/r2_final_results_report.md, r2_reviewer_coverage.md, r2_integrity_checks.json"
echo "Nothing was uploaded. Deposit the archives yourself if and where you choose."
