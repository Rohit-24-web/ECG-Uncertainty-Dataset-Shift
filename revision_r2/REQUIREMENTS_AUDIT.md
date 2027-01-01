# Audit of the R2 request against the contents of this ZIP

"Tested" means exercised by the test suite on synthetic data (see TEST_REPORT.md). "Workstation"
means it can only be confirmed by the real run.

| Requirement | In the ZIP | Tested | Still needs the workstation |
|---|---|---|---|
| Isolated R2 folder, outputs in outputs/revision_r2, R1 never written | `config.py` paths; R1 read only (`reuse_r1_model`, `r1_runs`) | yes | confirm paths |
| No torch/CUDA reinstall | `install_r2.sh` checks only; `--install-missing` pins torch | script syntax | run it |
| No uploads | no network code; archives local | n/a | |
| Phase 0 audit (env, GPU, RAM, disk, packages, source, datasets, checkpoints, predictions, compatibility, plan, runtime incl. pilot) | `experiments/e0_preflight.py` | yes (synthetic R1 tree) | real inventory (270/750) |
| Config + dataset fingerprints; no stale reuse | `training.run_fingerprint`, cache keys in `beats.py` | yes | |
| R2-E1 strict MIT-BIH (original, retrained strict, test-only diagnostic; DS1->DS2, swap, CV; 5 priority arms + extra arms in extended; disjointness assertions; full metric list; paired on common patients) | `experiments/e1_strict_mitbih.py` | yes | real results |
| R2-E2 INCART patients from headers, cross-check with official table, 75/32, 39/6/30, frozen, 4 arms, 5 seeds, same eval sets, train-only scaling, val for early stopping, paired differences, R1 superseded, zero-overlap audit | `patients.py`, `p_protocol.py`, `e2_incart.py` | yes (headers synthetic; R1 split real) | real headers |
| R2-E3 nested CV 5x3, pre-specified space, all trials saved, pooled/fold/seed results, class counts per fold, exploratory label | `e3_nested_cv.py` | yes (1 config in smoke) | full 8-config run |
| R2-E4 familiar vs unseen with guard intervals, segment-local processing, dedicated models, 8 detectors, unmatched and class-controlled, second split, confounding documented | `e4_patient_shift.py`, `beats.extract(segment=...)` | yes (guard 3 s on short synthetic records; 30 s on real) | real run |
| R2-E5 patient-cluster bootstrap, same clusters across seeds, seed-conditional + hierarchical, independent/joint/paired designs, >=2000 (default 5000) configurable, estimands, missing-class handling, paired tests, Holm, effect sizes, cluster counts, R1 tables recomputed, methods report, reference tests | `bootstrap.py`, `metrics.py`, `e5_statistics.py`, `STATISTICAL_METHODS.md` | yes (vs direct calculations) | |
| R2-E6 all seven conditions, paired cluster resampling, common target beats, availability reported, independent external resampling, categories separated, no subtraction, corrected Table 15 | `e6_shift.py` | yes | R1 checkpoints |
| R2-E7 five comparisons per set, machine count, Table 11 resolved, no equivalence | `e7_rr_context.py` | yes; Table 11 verified on R1's real tables | |
| R2-E8 one-to-one deterministic matching, 150 ms, canonical IDs, common matched targets, label check, full statistics, AA/AD/DD, detector timing with unmatched peaks, common pipeline incl. PTB-XL without labels | `matching.py`, `beats.py`, `e8_rpeak.py` | yes | real coverage |
| R2-E9 integrity checks incl. softmax scan and probability sums | `e9_integrity.py`, `integrity.py` | yes | |
| Runtime: GPU batch sizing, AMP, safe workers, one job, seeds, per-epoch checkpoints, resume, incremental saving, atomic writes, disk checks, early stopping on validation, timing/ETA, OOM handling, graceful stop | `training.py`, `run_r2.py`, `io.py`, `status.py` | CPU only | GPU paths |
| Modes audit/smoke_test/required/extended/full/resume/verify/package | `run_r2.py` | smoke, resume, audit, verify, package | |
| tmux operation, status/stop/resume/verify/collect scripts | `*.sh` | syntax only | detachment, reboot recovery |
| Required output files (all listed names) | written by the experiments; checked by E9 | yes (all present and non-empty in the smoke run) | |
| Figures PDF+PNG, CSV and LaTeX tables, traceable sources | `reporting.py` | yes | |
| Report generator (coverage, methods/results text, limitations, manuscript map, unsupported claims, old vs new) | `reporting.py`, `e5_statistics.consolidate` | yes | numbers after the run |
| Results bundle and predictions bundle | `archive.py` | yes (incl. tamper test) | |
| Synthetic WFDB tests, end-to-end mini pipeline, fresh-extract re-test | `tests/`, `synthetic.py` | yes | |
| R1 snapshot with hashes / resolver | `r1_snapshot/`, `r1_resolver.py` | yes | file-by-file comparison with the workstation copy |
| Notebook calling the real implementation | `ecg_revision_r2_master.ipynb` | cells compile | interactive use |
| docs, TEST_REPORT.md, FILE_MANIFEST.csv, SHA256SUMS.txt | root | | |

Not implemented as code, by design: automatic manuscript editing (the report generator produces
the material; the authors edit the manuscript), and any reviewer-acceptance claim.
