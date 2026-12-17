#!/usr/bin/env bash
# Starts run_pipeline.sh fully detached from this terminal: it keeps running after you
# close Antigravity, log out of SSH, or shut down your laptop. Uses tmux if available
# (so you can re-attach and watch), otherwise nohup + setsid.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done
OUT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"
mkdir -p "$OUT/run_logs"
LOG="$OUT/run_logs/pipeline_$(date +%Y%m%d_%H%M%S).log"

# A finished run (DONE / DONE_WITH_GAPS / FAILED / STOPPED) may leave an idle tmux session
# behind (older versions waited for Enter). Clear it; refuse only if a run is really active.
LAST=$(awk '{print $1}' "$OUT/run_logs/STATUS" 2>/dev/null)
if [ "$LAST" != "RUNNING" ]; then
  tmux kill-session -t ecg 2>/dev/null || true
elif [ -f "$OUT/run_logs/pipeline.pid" ] && kill -0 "$(cat "$OUT/run_logs/pipeline.pid")" 2>/dev/null \
     && pgrep -f "run_pipeline.sh" >/dev/null; then
  echo "A pipeline is already running (PID $(cat "$OUT/run_logs/pipeline.pid")). Use check_status.sh."
  exit 1
fi

# tmux / setsid start a fresh environment: pass every ECG_* setting (and PYTHON, GPU
# choice, conda/venv PATH) through explicitly.
ENVV="ECG_OUTPUT_ROOT=$OUT PATH=$PATH"
for v in $(env | grep -oE '^(ECG_[A-Z0-9_]+|PYTHON|CUDA_VISIBLE_DEVICES|VIRTUAL_ENV|CONDA_PREFIX|LD_LIBRARY_PATH)=' | tr -d '='); do
  [ "$v" = "ECG_OUTPUT_ROOT" ] && continue
  ENVV="$ENVV $v=${!v}"
done

if command -v tmux >/dev/null 2>&1; then
  tmux kill-session -t ecg 2>/dev/null || true
  tmux new-session -d -s ecg "env $ENVV bash '$HERE/run_pipeline.sh' 2>&1 | tee '$LOG'"
  sleep 2
  tmux list-panes -t ecg -F '#{pane_pid}' | head -1 > "$OUT/run_logs/pipeline.pid"
  echo "Started in tmux session 'ecg'.  Watch: tmux attach -t ecg   (detach: Ctrl-b then d)"
else
  nohup setsid env $ENVV bash "$HERE/run_pipeline.sh" > "$LOG" 2>&1 < /dev/null &
  echo $! > "$OUT/run_logs/pipeline.pid"
  echo "Started with nohup/setsid, PID $(cat "$OUT/run_logs/pipeline.pid")."
fi
ln -sf "$LOG" "$OUT/run_logs/pipeline_latest.log"
echo "Log   : $LOG"
echo "Status: bash $HERE/check_status.sh"
