#!/usr/bin/env bash
# Start revision R1 detached (tmux session "ecg_revision", else nohup + setsid).
# It keeps running when SSH / Antigravity / the laptop disconnect - NOT if the
# workstation itself is switched off or rebooted (then simply start it again: it resumes).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
d="$HERE"; while [ "$d" != "/" ]; do d="$(dirname "$d")"; [ -d "$d/data" ] && { BASE="$d"; break; }; done
OUT="${ECG_OUTPUT_ROOT:-$BASE/outputs}"
R1="${R1_ROOT:-$OUT/revision_r1}"
mkdir -p "$R1/run_logs"
if pgrep -f "run_revision_r1.sh" >/dev/null; then echo "revision R1 is already running"; exit 1; fi
if pgrep -f "run_pipeline.sh" >/dev/null; then echo "the main ECG pipeline is running - wait for it to finish"; exit 1; fi
tmux kill-session -t ecg_revision 2>/dev/null || true
LOG="$R1/run_logs/revision_$(date +%Y%m%d_%H%M%S).log"
ENVV="PATH=$PATH ECG_OUTPUT_ROOT=$OUT R1_ROOT=$R1"
for v in $(env | grep -oE '^(ECG_[A-Z0-9_]+|R1_[A-Z0-9_]+|PYTHON|CUDA_VISIBLE_DEVICES|VIRTUAL_ENV)=' | tr -d '='); do
  case "$v" in ECG_OUTPUT_ROOT|R1_ROOT) continue;; esac
  ENVV="$ENVV $v=${!v}"
done
if command -v tmux >/dev/null 2>&1; then
  tmux new-session -d -s ecg_revision "env $ENVV bash '$HERE/run_revision_r1.sh' 2>&1 | tee '$LOG'"
  echo "started in tmux session ecg_revision (watch: tmux attach -t ecg_revision; leave: Ctrl-b d)"
else
  nohup setsid env $ENVV bash "$HERE/run_revision_r1.sh" > "$LOG" 2>&1 < /dev/null &
  echo "started with nohup/setsid (PID $!)"
fi
ln -sf "$LOG" "$R1/run_logs/revision_latest.log"
echo "log: $LOG"
