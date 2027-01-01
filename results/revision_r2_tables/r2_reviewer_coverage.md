# R2 reviewer coverage

Status distinguishes code availability (IMPLEMENTED), synthetic tests (TESTED_SYNTHETIC), execution on the real data (COMPLETED_REAL_DATA), passing the integrity audit (VALIDATED) and the reviewer's acceptance, which no file can show.

## Comment 1: Patient independence (201/202, INCART record-level split)

- Category: **VALIDATED**
- Experiments: R2-P protocol/splits: VALIDATED; R2-E1 strict MIT-BIH: VALIDATED; R2-E2 INCART aggregation: VALIDATED
- Output tables with rows: 6/6 (r2_original_leakage_audit.csv, r2_patient_disjointness_report.csv, r2_mitbih_sensitivity_summary.csv, r2_mitbih_sensitivity_paired.csv, r2_incart_aggregation_summary.csv, r2_incart_aggregation_paired.csv)
- Reviewer acceptance: REQUIRES_MANUAL_REVIEW (to be judged by the authors and reviewer)

## Comment 2: Context model: nested CV or exploratory claims

- Category: **VALIDATED**
- Experiments: R2-E3 nested CV: VALIDATED
- Output tables with rows: 2/2 (r2_nested_cv_summary.csv, r2_nested_cv_trials.csv)
- Reviewer acceptance: REQUIRES_MANUAL_REVIEW (to be judged by the authors and reviewer)

## Comment 3: Patient-shift experiment (DS-2 halves)

- Category: **VALIDATED**
- Experiments: R2-E4 familiar vs unseen: VALIDATED; R2-E6 shift ladder: VALIDATED
- Output tables with rows: 2/2 (r2_patient_shift_summary.csv, r2_shift_ladder_summary.csv)
- Reviewer acceptance: REQUIRES_MANUAL_REVIEW (to be judged by the authors and reviewer)

## Comment 4: Statistics: patient-cluster bootstrap, no endpoint averaging, paired resampling

- Category: **VALIDATED**
- Experiments: R2-E5 statistics: VALIDATED; R2-E6 shift ladder: VALIDATED
- Output tables with rows: 4/4 (r2_corrected_bootstrap_summary.csv, r2_bootstrap_diagnostics.csv, r2_preprocessing_paired.csv, r2_original_vs_corrected_results.csv)
- Reviewer acceptance: REQUIRES_MANUAL_REVIEW (to be judged by the authors and reviewer)

## Comment 5: Interpretation: no equivalence claims; Table 11 counts

- Category: **VALIDATED**
- Experiments: R2-E7 RR/context: VALIDATED
- Output tables with rows: 2/2 (r2_rr_context_comparisons.csv, r2_significant_improvements.csv)
- Reviewer acceptance: REQUIRES_MANUAL_REVIEW (to be judged by the authors and reviewer)

## Comment 6: R-peak consistency: same matched beats, common extraction

- Category: **VALIDATED**
- Experiments: R2-E8 R-peak: VALIDATED
- Output tables with rows: 4/4 (r2_peak_matching_audit.csv, r2_peak_matching_coverage.csv, r2_matched_classification.csv, r2_detector_shift_summary.csv)
- Reviewer acceptance: REQUIRES_MANUAL_REVIEW (to be judged by the authors and reviewer)

