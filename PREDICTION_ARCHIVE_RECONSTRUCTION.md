# Revision R1 Prediction Archive Reconstruction Guide

## Why the Revision R1 Predictions Were Divided Into Sub-Archives

The original consolidated archive `ecg_predictions_revision_r1.zip` (`1,280,898,188` B, SHA-256 `64d06a58566e3c677ed53837f5016b65e0a1e827fd3e57776536cc0205d25711`) triggered 50 MiB upload parts on Figshare, which exceeded Figshare's 300-second per-part server timeout over the available upload connection (`~38–80 KB/s`).

Solely to accommodate network upload limits without altering any experimental prediction data, the exact **750** Revision R1 `.npz` files (`E1`–`E5`) were partitioned logically by **Experiment (`E1`–`E5`), Model, and Dataset** into **52 standalone `.zip` sub-archives** (`10.6–29.6 MiB` each; 2–3 upload chunks of `<= 10 MiB` on Figshare).

- Every individual `.npz` array (`y_true`, `y_pred`, `probs`, `mc_entropy`, `mc_mi`, `record`), filename, and archive path (`revision_r1/predictions/<filename>`) is **byte-identical** to the original archive.
- `ecg_predictions_round4_ds2.zip` (`75,911,917` B, `5,466,010` DS-2 beat rows) remains unchanged as a single archive.
- For the `E7` random-seed extension experiments, aggregate CSV tables, per-run result JSONs, and supporting implementation are provided; the additional `50` individual `E7` prediction arrays are not included in this release.

## Step-by-Step Reconstruction

1. Download all **52** `ecg_predictions_r1_*.zip` sub-archives, `PREDICTION_ARCHIVE_INDEX.csv`, and `reconstruct_predictions.py` into a single folder.
2. Run:
   ```bash
   python reconstruct_predictions.py --input-dir . --output-dir ./restored_workspace
   ```
   This restores all **750** files to `./restored_workspace/outputs/revision_r1/predictions/` and verifies each file's exact byte length and SHA-256 against `PREDICTION_ARCHIVE_INDEX.csv` (and `REVISION_R1_PREDICTION_MANIFEST.csv`).
3. Optional: add `--build-combined-zip ./ecg_predictions_revision_r1_reconstructed.zip` to assemble a single local `.zip` container. *(Note: ZIP container headers/timestamps differ from the original monolithic upload, so the reassembled `.zip` file hash is not claimed byte-identical to `64d06a58...`; all 750 individual `.npz` prediction files inside are byte-identical and verified by SHA-256.)*
