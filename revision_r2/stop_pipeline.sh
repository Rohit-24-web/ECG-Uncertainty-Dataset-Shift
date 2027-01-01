#!/usr/bin/env bash
# Stop safely. Default: the runner finishes the current epoch (checkpointed) and exits.
#   bash stop_pipeline.sh          graceful (STOP_REQUESTED file)
#   bash stop_pipeline.sh --now    also send Ctrl-C to the tmux session (graceful within one epoch)
#   bash stop_pipeline.sh --kill   kill the tmux session (last epoch checkpoint is kept)
source "$(dirname "$0")/scripts/common.sh"
touch "$R2_OUTPUT_ROOT/STOP_REQUESTED"; echo "STOP_REQUESTED written to $R2_OUTPUT_ROOT"
case "${1:-}" in
  --now) tmux send-keys -t "$R2_SESSION" C-c 2>/dev/null && echo "Ctrl-C sent";;
  --kill) tmux kill-session -t "$R2_SESSION" 2>/dev/null && echo "tmux session killed";
          [ -f "$R2_OUTPUT_ROOT/logs/r2_nohup.pid" ] && kill "$(cat "$R2_OUTPUT_ROOT/logs/r2_nohup.pid")" 2>/dev/null;;
esac
echo "Resume later with: bash resume_pipeline.sh"
