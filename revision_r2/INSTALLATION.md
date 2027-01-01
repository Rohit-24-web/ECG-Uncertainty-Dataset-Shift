# Installing Revision R2 on the workstation

Target: Linux GPU workstation, Ubuntu 22.04.5, RTX 3070 8 GB, Python 3.10.12 in
`<ECG_PROJECT_DIR>/env`, PyTorch 2.6.0 + CUDA 12.4 (already installed; R2 never changes it).

```bash
# 1. put the ZIP somewhere and check it (compare with the SHA-256 given with the download)
cd <ECG_PROJECT_DIR>
sha256sum ECG_REVISION_R2_COMPLETE.zip

# 2. unpack into the project folder (creates <ECG_PROJECT_DIR>/revision_r2/)
#    If revision_r2/ already exists, unpack elsewhere first and compare; do not overwrite outputs.
unzip -n ECG_REVISION_R2_COMPLETE.zip -d <ECG_PROJECT_DIR>/
cd <ECG_PROJECT_DIR>/revision_r2
sha256sum -c SHA256SUMS.txt | grep -v ': OK$' || echo "all files OK"

# 3. check the environment (no installation unless asked; torch is never touched)
bash install_r2.sh
#    only if it reports missing packages:
bash install_r2.sh --install-missing

# 4. tests (fast, about 1 min) and the synthetic end-to-end pipeline (about 10-20 min on CPU)
bash verify_results.sh
bash verify_results.sh --full

# 5. audit of the real data and R1 artefacts (no training)
<ECG_PROJECT_DIR>/env/bin/python run_r2.py --mode audit
less <ECG_PROJECT_DIR>/outputs/revision_r2/tables/r2_preflight_audit.md

# 6. everything, detached in tmux
bash start_background.sh full
```

Default locations (override with environment variables before any command):

| Variable | Default |
|---|---|
| `ECG_PROJECT_DIR` | `<ECG_PROJECT_DIR>` |
| `ECG_DATA_ROOT` | `$ECG_PROJECT_DIR/data` (raw MIT-BIH, INCART, SVDB under `data/physionet/`, PTB-XL under `data/ptbxl/`) |
| `R1_OUTPUT_ROOT` | `$ECG_PROJECT_DIR/outputs/revision_r1` (read only) |
| `R1_SOURCE_DIR` | `$ECG_PROJECT_DIR/project_source/ecg_project_revision` (compared, never imported) |
| `R2_OUTPUT_ROOT` | `$ECG_PROJECT_DIR/outputs/revision_r2` |

R2 imports R1's code from `revision_r2/r1_snapshot/` (hash-checked against
`r1_snapshot/SNAPSHOT_SHA256.json`); the preflight audit reports whether the workstation's R1
source is identical, file by file.
