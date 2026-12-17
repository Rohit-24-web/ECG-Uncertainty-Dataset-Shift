#!/usr/bin/env bash
# Shows whether the pipeline is running, its current step, the last log lines and GPU use.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done
OUT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"
echo "== status"; cat "$OUT/run_logs/STATUS" 2>/dev/null || echo "never started"
PID=$(cat "$OUT/run_logs/pipeline.pid" 2>/dev/null)
if pgrep -f "run_pipeline.sh" >/dev/null; then echo "pipeline process: ALIVE"; else echo "pipeline process: not running"; fi
echo "== last 25 log lines"; tail -n 25 "$OUT/run_logs/pipeline_latest.log" 2>/dev/null
echo "== Part II progress"
ls "$OUT"/results/tables/revision_*.csv 2>/dev/null | xargs -n1 basename 2>/dev/null
for f in "$OUT"/results/logs/annotated_progress_*.json; do [ -f "$f" ] && python3 -c "import json,sys;d=json.load(open('$f'));print(d['db'],d['status'],len(d['completed']),'records done',len(d['failed']),'failed')"; done
command -v nvidia-smi >/dev/null && { echo "== GPU"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader; }
[ -f "$OUT/REVIEWER_COVERAGE.md" ] && echo "== coverage report: $OUT/REVIEWER_COVERAGE.md"
