#!/usr/bin/env bash
# Shared settings for the R2 shell scripts. Override any value with environment variables.
R2_DIR="${R2_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ECG_PROJECT_DIR="${ECG_PROJECT_DIR:-$(cd "$R2_DIR/.." && pwd)}"
ECG_DATA_ROOT="${ECG_DATA_ROOT:-$ECG_PROJECT_DIR/data}"
R1_OUTPUT_ROOT="${R1_OUTPUT_ROOT:-$ECG_PROJECT_DIR/outputs/revision_r1}"
R2_OUTPUT_ROOT="${R2_OUTPUT_ROOT:-$ECG_PROJECT_DIR/outputs/revision_r2}"
R2_SESSION="${R2_SESSION:-ecg_r2}"

if [ -x "$ECG_PROJECT_DIR/env/bin/python" ]; then
  PY="${PY:-$ECG_PROJECT_DIR/env/bin/python}"
elif [ -x "$ECG_PROJECT_DIR/.venv/bin/python" ]; then
  PY="${PY:-$ECG_PROJECT_DIR/.venv/bin/python}"
else
  PY="${PY:-python3}"
fi

# Optional Linux workaround: only enable if your environment resolves a conflicting
# libexpat.so.1 (e.g., undefined symbol XML_SetHashSalt16Bytes) by setting:
#   export ECG_PRELOAD_LIBEXPAT=1
if [ "${ECG_PRELOAD_LIBEXPAT:-0}" = "1" ] && [ -z "${LD_PRELOAD:-}" ] && [ -f /lib/x86_64-linux-gnu/libexpat.so.1 ]; then
  export LD_PRELOAD=/lib/x86_64-linux-gnu/libexpat.so.1
fi

if [ -d "$R2_OUTPUT_ROOT/deps_overlay" ]; then
  export PYTHONPATH="$R2_OUTPUT_ROOT/deps_overlay${PYTHONPATH:+:$PYTHONPATH}"
fi

export ECG_PROJECT_DIR ECG_DATA_ROOT R1_OUTPUT_ROOT R2_OUTPUT_ROOT
mkdir -p "$R2_OUTPUT_ROOT/logs"
