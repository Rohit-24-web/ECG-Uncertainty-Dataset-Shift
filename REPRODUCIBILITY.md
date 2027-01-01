# Reproducibility Guide (`make-4730214` — Revision R2 `v2.0.0`)

This repository preserves both the **historical Revision R1 pipeline** (`v1.0.3`, `src/`, `experiments/`, `revision_r1/`, `results/revision_r1_tables/`) and the **corrected Revision R2 pipeline** (`v2.0.0`, `revision_r2/`, `results/revision_r2_tables/`, `results/revision_r2_figures/`).

## Executed Reference Environment (Revision R2)

- **Python:** `3.10.12`
- **PyTorch:** `2.6.0+cu124` (CUDA `12.4`)
- **Hardware:** NVIDIA GeForce RTX 3070 (8 GB), 32.5 GB RAM, Linux x86_64
- **Core packages:** `numpy==2.2.6`, `scipy==1.15.3`, `pandas==2.3.3`, `scikit-learn==1.7.2`, `wfdb==4.3.1`, `PyYAML==6.0.3`, `matplotlib==3.10.9` (full freeze: `results/revision_r2_tables/environment/pip_freeze.txt`).
- **Frozen protocol hash:** `9367620e4a0384053cd550c9b5a4e30799d4503873c609a90dd78eaf534a814a` (`R2-2026.12.31`).

> Note: Full GPU training was executed on the Linux workstation above. Release packaging and validation on Windows verified archives, manifests, prediction schemas, syntax, and metadata without re-running GPU training.

---

## Step-by-Step Guide (Revision R2)

### 1. Obtain the Official Datasets
No raw ECG waveforms are redistributed here. Download the original public databases directly from PhysioNet (and optionally Kaggle for historical R1 only) following [DATASET_SOURCES.md](DATASET_SOURCES.md):
- `mitdb` (`ODC-By v1.0`) — 48 records (44 non-paced used; `201`/`202` excluded in strict R2)
- `incartdb` (`ODC-By v1.0`) — 75 records from 32 patients (+ `files-patients-diagnoses.txt`)
- `svdb` (`ODC-By v1.0`) — 78 records
- `ptb-xl` (`CC BY 4.0`) — WFDB records (note: `ptbxl_database.csv` was not present in the executed R2 run, so `grouping_unit = record` was used)

### 2. Configure Paths
All paths are configurable via environment variables (no hardcoded user home directories):

```bash
# Linux / macOS:
export ECG_PROJECT_DIR="$(pwd)"
export ECG_DATA_ROOT="$ECG_PROJECT_DIR/data"
export R1_OUTPUT_ROOT="$ECG_PROJECT_DIR/outputs/revision_r1"
export R2_OUTPUT_ROOT="$ECG_PROJECT_DIR/outputs/revision_r2"
```

```powershell
# Windows PowerShell:
$env:ECG_PROJECT_DIR = (Get-Location).Path
$env:ECG_DATA_ROOT   = Join-Path $env:ECG_PROJECT_DIR "data"
$env:R1_OUTPUT_ROOT  = Join-Path $env:ECG_PROJECT_DIR "outputs\revision_r1"
$env:R2_OUTPUT_ROOT  = Join-Path $env:ECG_PROJECT_DIR "outputs\revision_r2"
```

You can also inspect or override `revision_r2/configs/r2_config.yaml`.

### 3. Install Dependencies
Install PyTorch (CPU or CUDA build matching your machine) first, then the R2 requirements:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install torch                # or the appropriate CUDA wheel from pytorch.org
pip install -r revision_r2/requirements_r2.txt
```

**Optional Linux `libexpat` workaround:** On some Linux systems where a third-party library places an older `libexpat.so.1` ahead of the system library (causing `undefined symbol: XML_SetHashSalt16Bytes`), opt in before running R2 shell scripts:
```bash
export ECG_PRELOAD_LIBEXPAT=1
```
This workaround is **disabled by default** and is not applied on systems that do not need it.

### 4. Run Preflight & Integrity Checks
```bash
cd revision_r2
python -m pytest -q -m "not slow"
python run_r2.py --mode audit
# Inspect: $R2_OUTPUT_ROOT/tables/r2_preflight_audit.md
```
To verify the bundled R1 snapshot hashes before running:
```bash
python -c "import json,hashlib,pathlib; d=json.loads(pathlib.Path('r1_snapshot/SNAPSHOT_SHA256.json').read_text()); bad=[k for k,v in d['files'].items() if hashlib.sha256((pathlib.Path('r1_snapshot')/k).read_bytes()).hexdigest()!=v]; print('OK' if not bad else f'BAD: {bad}')"
```

### 5. Execute Required Experiments (`E0`, `P`, `E1`, `E2`, `E8`, `E6`, `E7`, `E5`, `E9`)
```bash
cd revision_r2
python run_r2.py --mode required
# Or detached on Linux (tmux/nohup):
bash start_background.sh required
```

### 6. Execute Extended Experiments (Extra `E1` Arms, `E3` Nested CV, `E4` Familiar vs. Unseen)
```bash
cd revision_r2
python run_r2.py --mode extended
# Or run everything in order (required, then extended):
python run_r2.py --mode full
```

### 7. Resume Interrupted Execution
Training checkpoints are saved per epoch with run fingerprints (never retraining validated runs):
```bash
cd revision_r2
python run_r2.py --mode resume
# Or on Linux shell wrapper:
bash resume_pipeline.sh
```
Check status anytime with `bash check_status.sh` (or inspect `$R2_OUTPUT_ROOT/r2_status.json`).

### 8. Reproduce Statistics Only
If prediction files are already present (e.g., downloaded from Figshare):
```bash
cd revision_r2
python run_r2.py --mode required --stats-only
```
Statistical methods are fully documented in `revision_r2/STATISTICAL_METHODS.md` and `results/revision_r2_tables/r2_statistical_methods.md`.

> **Nested-CV bootstrap seed note (`E3` vs. `E7`):** `ctx.boot_seed(*key, family)` hashes `family` via `zlib.crc32` onto base seed `20261231`, so `R2-E3` (`family="E3 nested CV comparisons"`, `p_holm = 0.9484103`) and `R2-E7` (`family="R2 nested CV"`, `p_holm = 0.9172166`) use separate deterministic 5,000-replicate draws for the identical `E_ctx_causal` vs. `C_rr_causal` comparison (`diff = -0.044821`). **`R2-E7` (`r2_rr_context_comparisons.csv`) is the source for manuscript Table 12.**

### 9. Generate Tables, Figures, and Integrity Audit
```bash
cd revision_r2
python run_r2.py --mode verify
# Writes CSV/LaTeX tables under $R2_OUTPUT_ROOT/tables/, figures under $R2_OUTPUT_ROOT/figures/,
# and checks all 24 integrity assertions in r2_integrity_checks.json.
```

### 10. Download the Corresponding Figshare Release
Large beat-level prediction arrays (`595` prediction `.npz`, `40` detector score `.npz`, `r2_nested_cv_predictions.csv.gz`, and `r2_common_beat_manifest.csv.gz`) and full R2 bundles are hosted on Figshare:

- **Figshare Dataset Item:** `35364391` — https://doi.org/10.6084/m9.figshare.35364391
- **Historical R1 (preserved):** https://doi.org/10.6084/m9.figshare.35364391.v1
- If the R2 prediction archive is distributed as split sub-archives on Figshare, follow `R2_PREDICTION_RECONSTRUCTION.md` and run `python R2_RECONSTRUCT_PREDICTIONS.py` to reconstruct and SHA-256 verify all 637 entries.

---

## Reproducing Historical Revision R1 (`v1.0.3`)

Historical R1 code and summary tables remain preserved at the repository root:
```bash
pip install -r requirements.txt
python tests/sanity_check.py
bash run_pipeline.sh
python run_round4_partA.py
python run_round4_partB.py
bash run_revision_r1.sh
```
Check out tag `v1.0.3` to view the exact historical R1 state.
