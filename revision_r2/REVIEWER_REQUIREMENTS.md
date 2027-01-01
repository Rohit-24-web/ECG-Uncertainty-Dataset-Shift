# Reviewer 1 (new round): requirement-by-requirement implementation map

Status words: IMPLEMENTED (code connected to the runner), TESTED_SYNTHETIC (passes on synthetic
WFDB data), COMPLETED_REAL_DATA / VALIDATED only after the workstation run (see
`tables/r2_reviewer_coverage.md`, generated from the actual run).

## Comment 1. Patient independence

| Requirement | Where | Output |
|---|---|---|
| 201/202 grouped as one patient everywhere | `patients.py` (MITBIH_SAME_SUBJECT) | `r2_patient_mapping.csv` |
| Audit of the original protocols (DS-1->DS-2, swap, CV, aggregation, shift ladder) | `experiments/p_protocol.py` | `r2_original_leakage_audit.csv` |
| Strict protocol without 201 and 202 in train, validation and test, retrained | `experiments/e1_strict_mitbih.py` | `r2_mitbih_sensitivity_runs/summary/paired.csv` |
| Swapped protocol and DS-1 CV under the strict rule | same | same |
| Test-only exclusion diagnostic (R1 models, DS-2 without 202), labelled as diagnostic | same (`R1_test_only_excl202`) | same |
| Paired strict-vs-R1 comparison on identical evaluation patients | same | `r2_mitbih_sensitivity_paired.csv` |
| Disjointness assertions before any fit | `splits.assert_patient_disjoint`, `training.train_eval` | `r2_patient_disjointness_report.csv` |
| INCART patient numbers from WFDB headers + official cross-check, 75/32 verified | `patients.read_incart_patients` | `r2_patient_mapping.csv` |
| Pre-specified partition 16/3/13 patients, 39/6/30 records verified, frozen | `constants.INCART_PARTITION`, `p_protocol.freeze` | `r2_corrected_split_manifest.json`, `r2_frozen_protocol.json` |
| DS-1-only vs DS-1+INCART, causal RR and causal context, 5 seeds, same evaluation sets | `experiments/e2_incart.py` | `r2_incart_aggregation_*.csv` |
| Paired aggregated-minus-DS-1-only differences with patient-cluster intervals | same | `r2_incart_aggregation_paired.csv` |
| R1 aggregation marked contaminated and superseded, compared only descriptively | same | `r2_incart_aggregation_summary.csv` |
| Zero-overlap audit | `p_protocol.build` | `r2_patient_disjointness_report.csv` |

## Comment 2. Context model validation

Nested patient-grouped CV (5 outer x 3 inner, DS-1 without 201), pre-specified search space of
8 configurations (`constants.NESTED_SEARCH_SPACE`), every trial saved, scaling and early stopping
inside each partition, pooled out-of-fold, fold-level and seed-level results, patient-level
intervals, all labelled EXPLORATORY: `experiments/e3_nested_cv.py`, `r2_nested_cv_*.{json,csv}`.

## Comment 3. Patient shift

Dedicated models on the first 60 % of familiar recordings, a 30 s guard, evaluation on the last
30 % of familiar and unseen recordings, segments cut before filtering, RR and context built
inside each segment, early stopping on separate patients, a second patient split as sensitivity,
unmatched and normal-beats-only analyses, eight detectors, detector and arm comparisons:
`experiments/e4_patient_shift.py`, `r2_patient_shift_*.csv`. The DS-2 halves comparison stays only
as held-out cohort heterogeneity (`r2_shift_ladder_summary.csv`).

## Comment 4. Statistics

Patient-cluster bootstrap with exact vectorised replicates; seed-conditional and hierarchical
intervals of seed means; independent, joint and paired designs; null-shift two-sided tests with
Holm; three macro-F1 estimands; missing-class convention and counts; all R1 tables recomputed:
`src/ecg_r2/bootstrap.py`, `experiments/e5_statistics.py`, `STATISTICAL_METHODS.md`,
`r2_corrected_bootstrap_summary.csv`, `r2_bootstrap_diagnostics.csv`,
`r2_original_vs_corrected_results.csv`.

## Comment 5. Interpretation

Five comparisons per evaluation set, machine-counted significant improvements, Table 11
discrepancy resolved from R1's own tables (causal context 2 of 5; full context 3 of 5 with INCART
Holm p = 0.044), no equivalence language: `experiments/e7_rr_context.py`,
`r2_rr_context_comparisons.csv`, `r2_significant_improvements.csv`. Shift-ladder conclusions
restricted to the tested conditions: `experiments/e6_shift.py`.

## Comment 6. R-peak consistency

One-to-one deterministic matching at R1's 150 ms tolerance; canonical beat identities; full
matching statistics; common matched beats across AA/AD/DD; detector timing streams keep
unmatched detections; the same extraction for MIT-BIH, INCART, SVDB and PTB-XL; PTB-XL without
beat labels: `src/ecg_r2/matching.py`, `src/ecg_r2/beats.py`, `experiments/e8_rpeak.py`,
`r2_peak_matching_*.csv`, `r2_common_beat_manifest.csv.gz`, `r2_matched_classification.csv`,
`r2_detector_shift_summary.csv`.
