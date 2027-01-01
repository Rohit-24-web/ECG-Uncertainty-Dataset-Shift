#!/usr/bin/env bash
# Verify (and only if asked, complete) the Python environment for R2. Never touches PyTorch,
# CUDA or drivers; never modifies R1 files or datasets.
#   bash install_r2.sh                 check only
#   bash install_r2.sh --install-missing   pip-install missing non-torch packages, torch pinned
set -euo pipefail
source "$(dirname "$0")/scripts/common.sh"
echo "R2 directory : $R2_DIR"; echo "Python       : $PY"; echo "Outputs      : $R2_OUTPUT_ROOT"
"$PY" - <<'PYEOF'
import sys
print("python", sys.version.split()[0])
assert sys.version_info >= (3, 9), "Python 3.9+ required"
PYEOF
MISSING=$("$PY" - <<'PYEOF'
import importlib
need = {"numpy": "numpy", "scipy": "scipy", "pandas": "pandas", "sklearn": "scikit-learn",
        "yaml": "pyyaml", "wfdb": "wfdb", "matplotlib": "matplotlib", "pytest": "pytest"}
miss = []
for mod, pkg in need.items():
    try:
        importlib.import_module(mod)
    except Exception:
        miss.append(pkg)
try:
    import torch  # noqa
except Exception:
    print("TORCH_MISSING")
print(" ".join(miss))
PYEOF
)
if echo "$MISSING" | grep -q TORCH_MISSING; then
  echo "ERROR: PyTorch is not importable in $PY. R2 does not install PyTorch; activate the project venv." >&2; exit 2
fi
MISSING=$(echo "$MISSING" | grep -v TORCH_MISSING || true)
if [ -n "${MISSING// /}" ]; then
  echo "Missing packages: $MISSING"
  if [ "${1:-}" = "--install-missing" ]; then
    TV=$("$PY" -c "import torch;print(torch.__version__)")
    echo "torch==$TV" > "$R2_OUTPUT_ROOT/logs/r2_pip_constraints.txt"
    "$PY" -m pip install -c "$R2_OUTPUT_ROOT/logs/r2_pip_constraints.txt" $MISSING
  else
    echo "Re-run with --install-missing to install them (torch is pinned to its current version)."; exit 3
  fi
else
  echo "All Python dependencies present."
fi
"$PY" -c "import torch;print('torch', torch.__version__, 'CUDA build', torch.version.cuda, 'GPU available', torch.cuda.is_available())"
cd "$R2_DIR"
"$PY" -c "import sys;sys.path.insert(0,'src');from ecg_r2.r1_resolver import verify_snapshot;print('R1 snapshot verified:', verify_snapshot()['ok'])"
command -v tmux >/dev/null && echo "tmux: $(tmux -V)" || echo "WARNING: tmux not installed (sudo apt install tmux); start_background.sh will fall back to nohup."
echo "Next: bash verify_results.sh  (fast tests)  then  bash start_background.sh audit"
