#!/usr/bin/env bash
# Start the R2 pipeline detached (survives SSH/Antigravity disconnects and a closed laptop,
# as long as the workstation stays on).   bash start_background.sh [mode] [extra runner args]
#   modes: audit | smoke_test | required | extended | full (default) | resume | verify | package
set -euo pipefail
source "$(dirname "$0")/scripts/common.sh"
MODE="${1:-full}"; shift || true
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="$R2_OUTPUT_ROOT/logs/r2_${MODE}_${STAMP}.log"
LAUNCH="$R2_OUTPUT_ROOT/logs/r2_launch_${STAMP}.sh"
rm -f "$R2_OUTPUT_ROOT/STOP_REQUESTED"
{
  echo "#!/usr/bin/env bash"
  echo "cd $(printf %q "$R2_DIR")"
  echo "export ECG_PROJECT_DIR=$(printf %q "$ECG_PROJECT_DIR") ECG_DATA_ROOT=$(printf %q "$ECG_DATA_ROOT") R1_OUTPUT_ROOT=$(printf %q "$R1_OUTPUT_ROOT") R2_OUTPUT_ROOT=$(printf %q "$R2_OUTPUT_ROOT") PYTHONUNBUFFERED=1"
  if [ -n "${LD_PRELOAD:-}" ]; then echo "export LD_PRELOAD=$(printf %q "$LD_PRELOAD")"; fi
  if [ -n "${PYTHONPATH:-}" ]; then echo "export PYTHONPATH=$(printf %q "$PYTHONPATH")"; fi
  printf '%q run_r2.py --mode %q' "$PY" "$MODE"; for a in "$@"; do printf ' %q' "$a"; done
  echo " 2>&1 | tee -a $(printf %q "$LOG")"
  echo 'rc=${PIPESTATUS[0]}'
  echo "echo \"[exit \$rc] \$(date)\" | tee -a $(printf %q "$LOG")"
} > "$LAUNCH"
chmod +x "$LAUNCH"
if command -v tmux >/dev/null; then
  if tmux has-session -t "$R2_SESSION" 2>/dev/null; then
    echo "tmux session '$R2_SESSION' already exists. Attach: tmux attach -t $R2_SESSION  (or bash stop_pipeline.sh --kill)"; exit 1
  fi
  tmux new-session -d -s "$R2_SESSION" "bash $LAUNCH; exec bash"
  echo "started in tmux session '$R2_SESSION'"
else
  nohup bash "$LAUNCH" > /dev/null 2>&1 &
  echo $! > "$R2_OUTPUT_ROOT/logs/r2_nohup.pid"
  echo "tmux missing: started with nohup (pid $(cat "$R2_OUTPUT_ROOT/logs/r2_nohup.pid"))"
fi
echo "$LOG" > "$R2_OUTPUT_ROOT/logs/LATEST_LOG"
echo "log: $LOG"
echo "attach: tmux attach -t $R2_SESSION    detach: Ctrl-b then d    status: bash check_status.sh"
