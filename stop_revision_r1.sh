#!/usr/bin/env bash
# Safe stop: finished runs are on disk; start_revision_r1.sh resumes.
tmux kill-session -t ecg_revision 2>/dev/null && echo "tmux session stopped"
pkill -f "revision_r1.run_r1" 2>/dev/null; pkill -f "run_revision_r1.sh" 2>/dev/null
echo stopped
