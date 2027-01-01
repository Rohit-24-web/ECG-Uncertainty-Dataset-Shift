# R2 execution plan

## Order (required work first)

| Step | Mode | What | Needs | Training runs | Estimated time on the RTX 3070 |
|---|---|---|---|---|---|
| E0 | all | preflight audit, R1 inventory (270 checkpoints, 750 predictions), runtime estimate | R1 outputs | 0 | 5-10 min (loads every checkpoint and prediction once) |
| P | all | protocol freeze, patient mapping, original leakage audit, corrected splits | raw MIT-BIH (+INCART) | 0 | 2-5 min (first beat extraction is cached) |
| E1 | required | strict DS-1->DS-2 (5 arms x 10 seeds), strict swap (5 x 5), strict CV (5 x 5 folds x 3) | MIT-BIH; INCART/SVDB as extra evaluation sets | 150 | 1.5-2 h |
| E2 | required | patient-disjoint INCART aggregation (2 arms x 5 seeds x 2 protocols; DS-1-only runs are shared with E1 by fingerprint) | INCART headers | 10 new | 15-25 min |
| E8 | required | matching audit; detector-trained models (3 arms x 5 seeds); AA/AD/DD on common beats; detector-pipeline shift detection incl. PTB-XL | all databases | 15 | 40-60 min |
| E6 | required | corrected shift ladder, R1 and strict models (2 arms x 5 seeds each), 8 detectors | R1 E2 checkpoints | 0 (inference) | 2-3 h |
| E7 | required | five comparisons x five sets x protocols; counts; Table 11 | E1 predictions, R1 predictions | 0 | 5-15 min |
| E5 | required | all R1 tables recomputed with patient clusters; consolidation; original vs corrected | R1 predictions | 0 | 10-30 min |
| R, E9 | required | reports, figures, LaTeX tables, integrity audit | | 0 | < 5 min |
| E1 (extra arms) | extended | F, G, H arms (ds12 10 seeds, swap 5) | | 40 | 30-40 min |
| E3 | extended | nested CV: 5 arms x 5 outer x (8 configs x 3 inner + 3 refits) | | 675 | 3-4 h |
| E4 | extended | familiar vs unseen, 2 splits x 2 arms x 5 seeds, scoring | | 20 | 30-45 min |

Totals (assumptions below): required about 5-7 hours, extended about 4-5 hours, full about
9-12 hours. The runner writes `r2_runtime_report.json` with the estimate from R1's own training
logs and the measured minutes of every step.

Assumptions: R1's logs give a median of 12-28 s of training per run (early stopping after about
14 epochs, batch 128, AMP); evaluation with 20 MC-dropout passes adds about 60 %; beat
extraction runs once per database and pipeline and is cached; bootstrap statistics are exact and
vectorised (5000 replicates). GPU contention or a slower disk lengthens these figures.

## Modes

`required` never waits for extended work. `full` runs `required` completely (including reports
and the integrity audit), then `extended`, then refreshes the statistics and reports. `--hours H`
stops STARTING new training runs after H hours; finished work is saved, unfinished experiments
are marked PARTIAL, and `resume` continues. Seeds, replicates, datasets and arms are never reduced
silently: they are fixed in the frozen protocol, and a changed protocol stops the run.

## Reuse rules

* A trained model is reused only when its fingerprint (arm, training/validation records and
  segments, training configuration, seed, training-code version, R1 snapshot hash) matches.
* R1 checkpoints are loaded read-only, only for the R1_original model set of E6, after checking
  arm, architecture and hyper-parameters.
* R1 prediction files are reused for the original protocol, the test-only exclusion diagnostic,
  E5 and E7 (statistics only).
* Experiments whose partitions changed (strict MIT-BIH, INCART aggregation) are retrained; R1
  results are never copied into corrected tables.
