#!/usr/bin/env bash
# Progress, experiment status, GPU use and the end of the log.
source "$(dirname "$0")/scripts/common.sh"
echo "== tmux"; (tmux ls 2>/dev/null | grep "$R2_SESSION") || echo "no tmux session '$R2_SESSION'"
[ -f "$R2_OUTPUT_ROOT/STOP_REQUESTED" ] && echo "STOP_REQUESTED is set (pipeline stops after the current epoch/step)"
echo "== experiment status ($R2_OUTPUT_ROOT/r2_status.json)"
"$PY" - "$R2_OUTPUT_ROOT" <<'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
f = out / "r2_status.json"
if not f.exists():
    print("not started yet")
else:
    for k, v in json.loads(f.read_text()).items():
        print(f"  {k:<32} {v.get('status'):<24} {v.get('minutes', '')!s:>8} min  {(v.get('detail') or '')[:100]}")
runs = list((out / "runs").glob("*/result.json"))
print(f"  trained models with results: {len(runs)}")
st = out / "r2_state.json"
if st.exists():
    print("  state:", json.loads(st.read_text()))
PYEOF
echo "== GPU"; (nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv 2>/dev/null) || echo "nvidia-smi not available"
LOG=$(cat "$R2_OUTPUT_ROOT/logs/LATEST_LOG" 2>/dev/null || true)
echo "== last lines of ${LOG:-<no log>}"; [ -n "$LOG" ] && tail -n "${1:-25}" "$LOG"
