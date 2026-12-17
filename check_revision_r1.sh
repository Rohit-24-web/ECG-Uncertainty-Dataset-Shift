#!/usr/bin/env bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done
OUT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"; R1="${R1_ROOT:-$OUT/revision_r1}"
echo "== status";  cat "$R1/run_logs/STATUS" 2>/dev/null || echo "never started"
pgrep -f run_revision_r1.sh >/dev/null && echo "process: ALIVE" || echo "process: not running"
echo "== sections"; python3 -c "
import json,sys
try: d=json.load(open('$R1/status.json'))
except Exception: sys.exit()
for k,v in d.items(): print(f'  {k:<4} {v.get(\"status\"):<9} {v.get(\"minutes\",\"\")} {str(v.get(\"detail\",\"\"))[:120]}')"
echo "== finished runs: $(ls "$R1"/logs/*_result.json 2>/dev/null | wc -l)"
echo "== last log lines"; tail -n 15 "$R1/run_logs/revision_latest.log" 2>/dev/null
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
