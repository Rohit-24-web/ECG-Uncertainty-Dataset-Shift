#!/usr/bin/env bash
# Stops a running pipeline. Safe: everything finished so far is on disk and a re-run resumes.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done
OUT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"
tmux kill-session -t ecg 2>/dev/null && echo "tmux session stopped"
PID=$(cat "$OUT/run_logs/pipeline.pid" 2>/dev/null)
[ -n "$PID" ] && kill -- -"$PID" 2>/dev/null; [ -n "$PID" ] && kill "$PID" 2>/dev/null
pkill -f "papermill.*ecg_master_notebook" 2>/dev/null
echo "STOPPED  $(date '+%Y-%m-%d %H:%M:%S')  by stop_pipeline.sh" > "$OUT/run_logs/STATUS"
echo "stopped"
