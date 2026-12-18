# Reproducibility Guide (`make-4730214`)

## 1. Software Environment
Tested execution environment (`configs/revision_r1/environment.json` / `revision_r1/release/environment.json`):
- **Python:** `3.10.12`
- **PyTorch:** `2.6.0+cu124` (CUDA `12.4`)
- **Hardware:** NVIDIA GeForce RTX 3070 (8 GB), 32.5 GB RAM, Linux x86_64
- **Dependencies:** See `requirements.txt` (`numpy>=1.24`, `scipy>=1.10`, `pandas>=2.0`, `scikit-learn>=1.3`, `torch>=2.0`, `matplotlib>=3.7`, `PyYAML>=6.0`, `wfdb>=4.1`, `PyWavelets>=1.4`, `gradio>=4.0`).

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python tests/sanity_check.py
```

## 2. Inspecting Existing Results Without Retraining
All completed experimental tables, statistical analyses, and logs are already available without running GPU training:
- **GitHub repository (`results/`):** Contains 113 summary, per-seed, paired-test, and bootstrap CSV tables (`results/round1_to_4_tables/` and `results/revision_r1_tables/`).
- **Figshare archive (https://doi.org/10.6084/m9.figshare.35364391):** Contains the complete JSON run logs, figures, frozen `PROTOCOL.json`, `selection.json`, `data_integrity.json`, `provenance_ds2_vs_context.json`, and beat-level prediction files.
- **Mapping to manuscript:** See `RESULTS_INDEX.csv` for the exact table/figure-to-file mapping.

## 3. Prediction-File Availability & Provenance Disclosure
The release includes the complete set of 750 indexed Revision R1 prediction files and the available Round 4 beat-level prediction outputs. For the E7 random-seed extension experiments, aggregate results, per-run result files and supporting implementation are provided. The additional 50 individual E7 prediction arrays are not included in this release.

- **Revision R1 predictions (`ecg_predictions_r1_*.zip`, 52 logical sub-archives):** Partitioned from the consolidated `ecg_predictions_revision_r1.zip` (`1,280,898,188` B, SHA-256 `64d06a58566e3c677ed53837f5016b65e0a1e827fd3e57776536cc0205d25711`) solely to satisfy Figshare network upload chunk limits. Use `python reconstruct_predictions.py --input-dir . --output-dir ./restored` with `PREDICTION_ARCHIVE_INDEX.csv` to restore and verify all 750 byte-identical `.npz` files (`E1`–`E5`). Original detail: 750 `.npz` arrays (`E1`: 120, `E2`: 480, `E3`: 35, `E4`: 45, `E5`: 70; keys `y_true`, `y_pred`, `probs`, `mc_entropy`, `mc_mi`, `record`). Includes 30 identical file pairs (60 files) across `E2_ds12` and `E5_ds1only` (`C_rr_causal` and `E_ctx_causal`, seeds `0..4`, tested on `ds2`, `incart`, `svdb`), which share identical training splits, seeds, and test records; both experimental associations are preserved in `REVISION_R1_PREDICTION_MANIFEST.csv`.
- **Round 3 / Round 4 DS-2 predictions (`ecg_predictions_round4_ds2.zip`):** `round4_ds2_beat_predictions.csv.gz` (3,975,280 beat rows: 8 models × 10 seeds) and `round4_ds2_ctx_beat_predictions.csv.gz` (1,490,730 beat rows: 3 context models × 10 seeds).
- **Round 4 deduplication:** All 1,001 entries identical between the Original bundle and Round 4 bundle are stored once in `ecg_results_bundle_original.zip`, and the DS-2 prediction `.csv.gz` files are stored once in `ecg_predictions_round4_ds2.zip`, with full provenance tracked in `RELEASE_MANIFEST.json`.

## 4. Reproducing From Raw Datasets
1. Download MIT-BIH (`mitdb`), INCART (`incartdb`), SVDB (`svdb`), PTB-XL (`ptb-xl`), and optionally Kaggle `shayanfazeli/heartbeat` per `DATASET_SOURCES.md`.
2. Export `ECG_DATA_ROOT=/path/to/data` and `ECG_OUTPUT_ROOT=/path/to/outputs`.
3. Run Original / Round 2 / Round 3 experiments:
   ```bash
   bash run_pipeline.sh
   ```
4. Run Round 4 Part A (per-record DS-2 error & RR diagnosis) and Part B (exploratory context models):
   ```bash
   python run_round4_partA.py
   python run_round4_partB.py
   ```
5. Run Revision R1 (`E1`–`E9`, frozen protocol):
   ```bash
   bash run_revision_r1.sh
   ```
