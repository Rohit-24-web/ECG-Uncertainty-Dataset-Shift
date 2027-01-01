# R2 preflight audit

Version R2-2026.12.31; 2026-12-31 16:40:43

## Environment

- r2_version: R2-2026.12.31
- python: 3.10.12
- executable: <ECG_PROJECT_DIR>/env/bin/python
- platform: Linux-6.8.0-149-generic-x86_64-with-glibc2.35
- cpu_count: 20
- ram_total_gb: 32.55
- ram_available_gb: 21.37
- torch_cuda_build: 12.4
- cuda_available: True
- gpu: NVIDIA GeForce RTX 3070
- gpu_memory_gb: 8.21
- gpu_free_gb: 7.27
- amp: enabled (CUDA autocast in R1 Trainer)
- disk_free_gb_outputs: 34.6

## Packages

- numpy: 2.2.6
- scipy: 1.15.3
- pandas: 2.3.3
- sklearn: 1.7.2
- torch: 2.6.0+cu124
- wfdb: 4.3.1
- yaml: 6.0.3
- matplotlib: 3.10.9

## Datasets

```
{
 "directories": {
  "mitdb": "<ECG_PROJECT_DIR>/data/physionet/mitdb",
  "incart": "<ECG_PROJECT_DIR>/data/physionet/incart",
  "svdb": "<ECG_PROJECT_DIR>/data/physionet/svdb"
 },
 "n_records": {
  "mitdb": 48,
  "incart": 75,
  "svdb": 78
 },
 "incart_mapping": {
  "n_records": 75,
  "n_patients": 32,
  "n_header_confirmed": 75,
  "n_official_only": 0,
  "official_source": "https://physionet.org/content/incartdb/1.0.0/files-patients-diagnoses.txt",
  "complete": true
 },
 "ptbxl": {
  "dir": "<ECG_PROJECT_DIR>/data/ptbxl/WFDB",
  "n_records": 21837,
  "metadata": null,
  "patient_ids_available": false
 },
 "problems": {}
}
```

## R1 artefacts

```
{
 "n_checkpoints": 270,
 "n_predictions": 750,
 "expected": {
  "checkpoints": 270,
  "predictions": 750,
  "checkpoints_by_experiment": {
   "E1": 120,
   "E2": 80,
   "E3": 35,
   "E4": 15,
   "E5": 20
  }
 },
 "by_experiment_checkpoints_predictions": {
  "E1": [
   120,
   120
  ],
  "E2": [
   80,
   480
  ],
  "E3": [
   35,
   35
  ],
  "E4": [
   15,
   45
  ],
  "E5": [
   20,
   70
  ]
 },
 "unreadable_checkpoints": [],
 "incompatible_checkpoints": [],
 "bad_predictions": [],
 "predictions_with_beat_ids": 0
}
```

## What must be retrained, re-run or only recomputed

- **R2-E1 strict MIT-BIH**: retraining. 201 is in R1's DS-1 validation set, 202 in R1's DS-2 test set and swap training set; every DS-1 CV fold contains 201. Reuse: R1 predictions for the original protocol and the test-only exclusion diagnostic (inference not needed).
- **R2-E2 INCART aggregation**: retraining. R1 aggregation split shares 16 of 22 test patients with training/validation. Reuse: none (R1 E5 is superseded and reported only descriptively).
- **R2-E3 nested CV**: retraining (extended mode). new design. Reuse: none.
- **R2-E4 familiar vs unseen**: retraining (extended mode). R1 models saw complete recordings. Reuse: none.
- **R2-E5 statistics**: statistical recomputation. patient clusters, no endpoint averaging. Reuse: all R1 prediction files.
- **R2-E6 shift ladder**: inference + statistics. scores not stored by R1; corrected intervals need per-seed scores. Reuse: R1 E2 checkpoints (A_wave, C_rr_causal, seeds 0-4) read only; strict models from E1.
- **R2-E7 RR/context**: statistical recomputation. corrected paired tests. Reuse: R1 predictions + E1 strict predictions.
- **R2-E8 R-peak**: inference + retraining of detector-trained arms. R1 matching not one-to-one; R1 files have no beat ids. Reuse: strict annotation-trained models from E1.
- **R2-E9 integrity**: checks only. . Reuse: all outputs.

## Runtime estimate

```
{
 "source": "270 R1 training logs",
 "median_train_seconds_per_run": 14.075,
 "n_training_runs_required": 175,
 "n_training_runs_extended": 725,
 "required_training_hours": 1.09,
 "extended_training_hours": 4.54,
 "statistics_note": "bootstrap is vectorised and exact; ~1-3 min per evaluation family at 5000 replicates on CPU",
 "first_run_extraction_note": "beat extraction for ~25 pipeline/database combinations is cached after the first pass (~20-40 min once)",
 "pilot": {
  "device": "cuda",
  "batch_size": 128,
  "seconds_per_step": 0.00274,
  "estimated_seconds_per_epoch_37k_beats": 0.79,
  "estimated_seconds_per_run_15_epochs_plus_eval": 19.0
 }
}
```

## Gaps

- none
