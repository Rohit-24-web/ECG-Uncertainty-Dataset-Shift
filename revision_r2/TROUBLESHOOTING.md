# Troubleshooting R2 without outside help

First look at: `bash check_status.sh`, then `outputs/revision_r2/r2_status.json` (each
experiment's status, error and full traceback), then the log named in `logs/LATEST_LOG`.

| Symptom | Meaning | What to do |
|---|---|---|
| `raw MIT-BIH not found` | discovery found no folder with `100.hea` + `100.atr` | `export ECG_DATA_ROOT=/path/that/contains/physionet` and rerun; R2 searches 6 levels deep |
| E2 FAILED `INCART patient mapping incomplete` | fewer than 75 records / 32 patients | check `data/physionet/incartdb`; R2 will not guess identities |
| E2 FAILED `record counts ... differ from the pre-specified` | the patient partition does not give 39/6/30 records | genuine feasibility problem: do NOT edit the partition to fit; document it and pre-specify a new partition before any fitting |
| `PatientMappingError: header says patient X, official table Y` | header and PhysioNet table disagree | check the files' integrity (re-download from PhysioNet into a NEW folder) |
| `HyperparameterError` | R1's `hyperparameters.json` not found | set `R1_OUTPUT_ROOT`; `--allow-default-hparams` exists but changes the models (avoid) |
| `ProtocolChanged` | code/config differs from the frozen protocol | restore the original files (`sha256sum -c SHA256SUMS.txt`) or deliberately use a new `R2_OUTPUT_ROOT` |
| `FingerprintMismatch` | a run folder's fingerprint differs from its content | never delete R1 files; move the offending `outputs/revision_r2/runs/<id>` folder aside and resume |
| `SnapshotError` | a file in `r1_snapshot/` was modified | restore it from the ZIP |
| E6 PARTIAL `R1 ... checkpoint missing` | an R1 E2 checkpoint is absent | E6 continues with the strict models; restore the R1 checkpoint to recompute the R1_original rows |
| E6 PARTIAL `R1 batch_size/dropout ... differs` | R1 checkpoints do not match the R1 hyper-parameter record | do not force; report it (REQUIRES_MANUAL_REVIEW) |
| `CUDA out of memory` | rare with this model | R2 halves the batch automatically (recorded as a deviation); otherwise close other GPU jobs and `bash resume_pipeline.sh` |
| status `PARTIAL ... time budget reached` | `--hours` limit | `bash resume_pipeline.sh` |
| integrity check failed | `tables/r2_integrity_checks.json` lists each failure | read the failure list; fix code bugs only, never partitions or results |
| tmux session missing after reboot | reboots end tmux | `bash resume_pipeline.sh` (optional automatic resume: `scripts/crontab_reboot_example.txt`) |

## Commands

```bash
cd <ECG_PROJECT_DIR>/revision_r2
bash check_status.sh                  # status, GPU, last log lines
tmux attach -t ecg_r2                 # watch live; detach with Ctrl-b then d
bash stop_pipeline.sh                 # graceful stop after the current epoch
bash stop_pipeline.sh --kill          # immediate (last epoch checkpoint kept)
bash resume_pipeline.sh               # continue (also after a reboot)
PY=<ECG_PROJECT_DIR>/env/bin/python
$PY run_r2.py --mode required --only E2        # one experiment (protocol step runs first)
$PY run_r2.py --mode required --stats-only     # statistics, reports, audit only
$PY run_r2.py --mode verify                    # integrity + archive checks
bash collect_results.sh                        # archives + SHA-256
$PY -m pytest -q -m "not slow"                 # fast tests
$PY -m pytest -q tests/test_bootstrap_metrics.py -k mean_auroc   # one test
```

## Fixing a genuine bug

1. Reproduce it on synthetic data: `$PY run_r2.py --mode smoke_test --out /tmp/r2_debug`.
2. Fix the code, add a test, run `$PY -m pytest -q`.
3. If the fix changes `constants.py`, `bootstrap.py` or `metrics.py`, the protocol hash changes:
   that is intended. Do it only for a real bug, record why, and use a new `R2_OUTPUT_ROOT`.
4. Never change partitions, seeds, replicate counts, arms or evaluation sets to change a result.
