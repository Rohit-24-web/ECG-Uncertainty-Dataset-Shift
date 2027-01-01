#!/usr/bin/env bash
# Resume after a stop, crash or reboot: repeats the last mode; finished runs are skipped by
# fingerprint and interrupted runs continue from their last epoch checkpoint.
source "$(dirname "$0")/scripts/common.sh"
rm -f "$R2_OUTPUT_ROOT/STOP_REQUESTED"
tmux kill-session -t "$R2_SESSION" 2>/dev/null || true
exec bash "$(dirname "$0")/start_background.sh" resume "$@"
