# Revision R2: ECG uncertainty and dataset-shift study (MAKE, make-4730214)

Self-contained implementation of every correction requested in the new reviewer round
(Reviewer 1, comments 1-6), built on the R1 code and outputs without modifying them.

* Start here: `INSTALLATION.md`, then `EXECUTION_PLAN.md`.
* What each reviewer request maps to: `REVIEWER_REQUIREMENTS.md`.
* Order, runtime, reuse rules: `EXECUTION_PLAN.md`. Statistics: `STATISTICAL_METHODS.md`.
* Problems: `TROUBLESHOOTING.md`. Test evidence from the build: `TEST_REPORT.md`.

## Layout

```
run_r2.py                    runner (modes: audit, smoke_test, required, extended, full,
                             resume, verify, package; --only, --stats-only, --hours)
ecg_revision_r2_master.ipynb notebook calling run_r2 section by section (copy in notebooks/)
configs/r2_config.yaml       paths (env-overridable), seeds, bootstrap replicates
src/ecg_r2/                  library: patients, splits, matching, beats, features, data,
                             metrics, bootstrap, detectors, training, integrity, reporting,
                             archive, synthetic
experiments/                 p_protocol, e0_preflight, e1 ... e9 (one module per experiment)
r1_snapshot/                 R1 code reused by R2 (hash-checked; SNAPSHOT_SHA256.json)
tests/                       pytest suite (+ fixtures: R1's real split files and tables)
scripts/common.sh            shared shell settings; crontab_reboot_example.txt (optional)
*.sh                         install, start_background (tmux), check_status, stop, resume,
                             verify_results, collect_results
```

## Outputs (`<ECG_PROJECT_DIR>/outputs/revision_r2/`)

`tables/` all `r2_*.csv/json/md` results listed in the request, `tables/latex/`, `figures/`
(PDF + PNG, with `figure_sources.json` tying each figure to the table hash), `runs/` (one folder
per trained model: fingerprint, checkpoints, logs, scaler), `predictions/` (per-beat predictions
with beat identities), `scores/` (detector scores), `logs/`, `r2_status.json`,
`ECG_R2_RESULTS_BUNDLE.zip` (light: tables, figures, reports, manifests, logs, run metadata,
source snapshot) and `ECG_R2_PREDICTIONS.zip` (per-beat predictions and scores). Nothing is
uploaded.

## What R2 changes relative to R1

1. Records 201 and 202 are one patient; a strict protocol removes both everywhere and retrains.
2. INCART is split by patient (header patient numbers, verified against PhysioNet), with a
   pre-specified, frozen partition (39/6/30 records); R1's record-level aggregation is superseded.
3. Nested patient-grouped CV for the context models (exploratory).
4. A dedicated familiar-versus-unseen patient experiment; the DS-2 halves comparison is renamed
   held-out cohort heterogeneity.
5. Patient-cluster bootstrap with exact replicate statistics; intervals of seed means per
   replicate (never averaged endpoints); joint resampling for matched designs; null-shift tests
   with Holm; explicit estimands and missing-class handling.
6. One-to-one R-peak matching, canonical beat identities, common matched beats, detector timing
   streams that keep unmatched detections, one extraction pipeline for all databases.
