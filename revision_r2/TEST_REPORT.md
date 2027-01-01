# R2 test report

Result: PASSED

Both runs below were made on fresh extractions of the delivered ZIP (imports verified to come
from the extracted copy), with the complete suite, including the end-to-end pipeline on synthetic
WFDB data (every experiment E0-E9, reports, archives, integrity audit, then `--mode resume`
confirming that nothing is retrained).

## Run 1: workstation-like library versions

Run: 2026-12-31 13:07:15 in the fresh extraction of the ZIP, Python 3.11 + PyTorch 2.6.0 (workstation versions of torch), numpy 1.26, pandas 2.1, wfdb 4.1, CPU; 51 tests, 0 failed, 6.3 min.

Result: PASSED

Environment: Python 3.11.18 on Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; torch 2.6.0+cu124 (CPU); numpy 1.26.4; pandas 2.1.4; scipy 1.11.4; scikit-learn 1.3.2; wfdb 4.1.2.

## Run 2: newer library versions

Run: 2026-12-31 13:13:23 in the fresh extraction of the ZIP, Python 3.13 + PyTorch 2.16 (newer libraries), CPU; 51 tests, 0 failed, 6.1 min.

Result: PASSED

Environment: Python 3.13.18 on Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; torch 2.16.0+cu132 (CPU); numpy 2.5.3; pandas 3.0.5; scipy 1.18.1; scikit-learn 1.9.1; wfdb 7.2.0.

## Checks made on R1's real records (fixtures copied from the R1 outputs)

* `aggregation_split.json` with the official PhysioNet INCART mapping: 37/3/35 records, 25/2/22
  patients, 15 test patients shared with training and 1 with validation, i.e. 16 of 22
  (test_r1_incart_split_leakage_detected_from_real_r1_file).
* `swap_split.json`: record 202 in training and 201 in test (test_strict_protocols_exclude_201_202_and_are_disjoint).
* R1's paired tables: causal context better than causal RR on 2 of 5 sets (SVDB, swap); full
  context better than non-causal RR on 3 of 5 (INCART Holm p = 0.044, SVDB, swap)
  (test_table11_counts_from_real_r1_tables).
* R1's prediction index: 750 files, naming identical to R2's R1 run-id formula
  (test_arms_and_run_ids_identical_to_r1). R2's arms equal R1's arms.
* R2's annotated-peak inputs equal R1's inputs for all feature sets (computed with R1's own code
  from the snapshot; test_r2_annotation_inputs_equal_r1_inputs, synthetic signals).

## Faults found and fixed while testing

* Interrupted training sessions were not counted in the run metadata (resume still worked);
  fixed by writing the metadata in a `finally` block.
* Figure error bars failed when a percentile interval did not contain the point estimate;
  bars are now clipped at the point (the full interval stays in the tables).
* Archive verification picked up the project's own SHA256SUMS.txt inside the source snapshot;
  found only by the fresh-extraction test; it now uses the archive's top-level manifest
  (regression test added).
* The softmax scanner flagged R1's row-wise `_softmax` (positional axis); it now reads the
  reductions inside local definitions (a whole-array softmax is still flagged; tested).
* Seed-level rows without intervals were treated as missing intervals by the integrity audit;
  only interval-bearing rows are now checked.
* In the smoke run, the reuse check correctly refused synthetic R1 checkpoints whose
  hyper-parameter record differed from the R2 configuration; the smoke set-up now reads the
  synthetic R1 record first, as the workstation run does.
* One reference value in a Holm test was wrong in the test itself (corrected to the textbook value).

## Run 1 test list

| Test file | Test | Result | Seconds |
|---|---|---|---|
| test_bootstrap_metrics | test_pair_count_auroc_equals_sklearn_and_ties | passed | 0.0 |
| test_bootstrap_metrics | test_replicates_equal_naive_resampled_concatenation_with_multiplicities | passed | 0.0 |
| test_bootstrap_metrics | test_joint_resampling_uses_the_same_clusters_on_both_sides | passed | 0.0 |
| test_bootstrap_metrics | test_mean_auroc_ci_is_percentile_of_replicate_means_not_averaged_endpoints | passed | 0.0 |
| test_bootstrap_metrics | test_paired_detector_difference_shares_replicates | passed | 0.0 |
| test_bootstrap_metrics | test_classification_bootstrap_matches_naive_recomputation | passed | 0.0 |
| test_bootstrap_metrics | test_paired_bootstrap_same_indices_and_null_shift_p | passed | 0.0 |
| test_bootstrap_metrics | test_missing_class_convention_and_replicate_counts | passed | 0.0 |
| test_bootstrap_metrics | test_holm_against_reference_values | passed | 0.0 |
| test_bootstrap_metrics | test_align_runs_by_identity_never_by_position | passed | 0.0 |
| test_bootstrap_metrics | test_ece_and_balanced_accuracy | passed | 0.0 |
| test_bootstrap_metrics | test_percentile_ci_ignores_invalid_replicates | passed | 0.0 |
| test_io_integrity_archive | test_json_serialisation_of_numpy_and_pandas | passed | 0.0 |
| test_io_integrity_archive | test_atomic_write_keeps_old_file_on_failure | passed | 0.0 |
| test_io_integrity_archive | test_empty_table_has_header_and_savez_has_no_pickles | passed | 0.0 |
| test_io_integrity_archive | test_probability_assertions | passed | 0.0 |
| test_io_integrity_archive | test_softmax_scanner_flags_whole_array_softmax | passed | 0.4 |
| test_io_integrity_archive | test_safe_archive_and_tamper_detection | passed | 0.0 |
| test_io_integrity_archive | test_bundles_exclude_checkpoints | passed | 0.0 |
| test_io_integrity_archive | test_reviewer_coverage_needs_real_runs_not_just_files | passed | 0.0 |
| test_io_integrity_archive | test_notebook_cells_compile | passed | 0.0 |
| test_matching_beats | test_one_to_one_and_r1_reuse | passed | 0.0 |
| test_matching_beats | test_maximum_cardinality_where_greedy_nearest_fails | passed | 0.0 |
| test_matching_beats | test_missing_and_extra_peaks_and_tolerance_boundary | passed | 0.0 |
| test_matching_beats | test_deterministic_ties_and_sorted_input | passed | 0.0 |
| test_matching_beats | test_detector_rr_uses_all_detections_including_unmatched | passed | 0.0 |
| test_matching_beats | test_causal_context_ignores_future_beats_full_context_does_not | passed | 0.0 |
| test_matching_beats | test_r2_annotation_inputs_equal_r1_inputs | passed | 1.6 |
| test_matching_beats | test_canonical_beat_ids_and_shared_subsample | passed | 0.0 |
| test_matching_beats | test_segment_extraction_does_not_see_outside_signal | passed | 0.1 |
| test_patients_splits | test_mitbih_201_202_grouped_and_nothing_else | passed | 0.0 |
| test_patients_splits | test_incart_header_parsing | passed | 0.0 |
| test_patients_splits | test_official_mapping_and_partition_counts | passed | 0.0 |
| test_patients_splits | test_official_table_parser | passed | 0.0 |
| test_patients_splits | test_incart_headers_read_and_cross_checked | passed | 0.0 |
| test_patients_splits | test_header_disagreement_is_an_error | passed | 0.0 |
| test_patients_splits | test_r1_incart_split_leakage_detected_from_real_r1_file | passed | 0.0 |
| test_patients_splits | test_strict_protocols_exclude_201_202_and_are_disjoint | passed | 0.0 |
| test_patients_splits | test_cv_and_nested_folds_isolated | passed | 0.0 |
| test_r1_compat_pipeline | test_all_modules_import | passed | 0.0 |
| test_r1_compat_pipeline | test_snapshot_verified_and_imports_come_from_it | passed | 0.0 |
| test_r1_compat_pipeline | test_arms_and_run_ids_identical_to_r1 | passed | 0.0 |
| test_r1_compat_pipeline | test_table11_counts_from_real_r1_tables | passed | 0.0 |
| test_r1_compat_pipeline | test_missing_dataset_fails_only_that_experiment | passed | 0.4 |
| test_r1_compat_pipeline | test_protocol_freeze_refuses_changes | passed | 0.0 |
| test_r1_compat_pipeline | test_end_to_end_smoke_pipeline | passed | 370.5 |
| test_training_resume | test_fingerprint_identity | passed | 0.0 |
| test_training_resume | test_interrupted_run_resumes_and_never_retrains | passed | 0.7 |
| test_training_resume | test_fingerprint_collision_refused_and_leakage_refused | passed | 0.2 |
| test_training_resume | test_scaler_is_fitted_on_training_rows_only | passed | 0.0 |
| test_training_resume | test_r1_checkpoint_reuse_checks | passed | 0.0 |

## Run 2 test list

| Test file | Test | Result | Seconds |
|---|---|---|---|
| test_bootstrap_metrics | test_pair_count_auroc_equals_sklearn_and_ties | passed | 0.0 |
| test_bootstrap_metrics | test_replicates_equal_naive_resampled_concatenation_with_multiplicities | passed | 0.1 |
| test_bootstrap_metrics | test_joint_resampling_uses_the_same_clusters_on_both_sides | passed | 0.0 |
| test_bootstrap_metrics | test_mean_auroc_ci_is_percentile_of_replicate_means_not_averaged_endpoints | passed | 0.0 |
| test_bootstrap_metrics | test_paired_detector_difference_shares_replicates | passed | 0.0 |
| test_bootstrap_metrics | test_classification_bootstrap_matches_naive_recomputation | passed | 0.0 |
| test_bootstrap_metrics | test_paired_bootstrap_same_indices_and_null_shift_p | passed | 0.0 |
| test_bootstrap_metrics | test_missing_class_convention_and_replicate_counts | passed | 0.0 |
| test_bootstrap_metrics | test_holm_against_reference_values | passed | 0.0 |
| test_bootstrap_metrics | test_align_runs_by_identity_never_by_position | passed | 0.0 |
| test_bootstrap_metrics | test_ece_and_balanced_accuracy | passed | 0.0 |
| test_bootstrap_metrics | test_percentile_ci_ignores_invalid_replicates | passed | 0.0 |
| test_io_integrity_archive | test_json_serialisation_of_numpy_and_pandas | passed | 0.0 |
| test_io_integrity_archive | test_atomic_write_keeps_old_file_on_failure | passed | 0.0 |
| test_io_integrity_archive | test_empty_table_has_header_and_savez_has_no_pickles | passed | 0.0 |
| test_io_integrity_archive | test_probability_assertions | passed | 0.0 |
| test_io_integrity_archive | test_softmax_scanner_flags_whole_array_softmax | passed | 0.3 |
| test_io_integrity_archive | test_safe_archive_and_tamper_detection | passed | 0.0 |
| test_io_integrity_archive | test_bundles_exclude_checkpoints | passed | 0.0 |
| test_io_integrity_archive | test_reviewer_coverage_needs_real_runs_not_just_files | passed | 0.0 |
| test_io_integrity_archive | test_notebook_cells_compile | passed | 0.0 |
| test_matching_beats | test_one_to_one_and_r1_reuse | passed | 0.0 |
| test_matching_beats | test_maximum_cardinality_where_greedy_nearest_fails | passed | 0.0 |
| test_matching_beats | test_missing_and_extra_peaks_and_tolerance_boundary | passed | 0.0 |
| test_matching_beats | test_deterministic_ties_and_sorted_input | passed | 0.0 |
| test_matching_beats | test_detector_rr_uses_all_detections_including_unmatched | passed | 0.1 |
| test_matching_beats | test_causal_context_ignores_future_beats_full_context_does_not | passed | 0.0 |
| test_matching_beats | test_r2_annotation_inputs_equal_r1_inputs | passed | 1.1 |
| test_matching_beats | test_canonical_beat_ids_and_shared_subsample | passed | 0.0 |
| test_matching_beats | test_segment_extraction_does_not_see_outside_signal | passed | 0.0 |
| test_patients_splits | test_mitbih_201_202_grouped_and_nothing_else | passed | 0.0 |
| test_patients_splits | test_incart_header_parsing | passed | 0.0 |
| test_patients_splits | test_official_mapping_and_partition_counts | passed | 0.0 |
| test_patients_splits | test_official_table_parser | passed | 0.0 |
| test_patients_splits | test_incart_headers_read_and_cross_checked | passed | 0.0 |
| test_patients_splits | test_header_disagreement_is_an_error | passed | 0.0 |
| test_patients_splits | test_r1_incart_split_leakage_detected_from_real_r1_file | passed | 0.0 |
| test_patients_splits | test_strict_protocols_exclude_201_202_and_are_disjoint | passed | 0.0 |
| test_patients_splits | test_cv_and_nested_folds_isolated | passed | 0.0 |
| test_r1_compat_pipeline | test_all_modules_import | passed | 0.0 |
| test_r1_compat_pipeline | test_snapshot_verified_and_imports_come_from_it | passed | 0.0 |
| test_r1_compat_pipeline | test_arms_and_run_ids_identical_to_r1 | passed | 0.0 |
| test_r1_compat_pipeline | test_table11_counts_from_real_r1_tables | passed | 0.0 |
| test_r1_compat_pipeline | test_missing_dataset_fails_only_that_experiment | passed | 0.4 |
| test_r1_compat_pipeline | test_protocol_freeze_refuses_changes | passed | 0.0 |
| test_r1_compat_pipeline | test_end_to_end_smoke_pipeline | passed | 354.0 |
| test_training_resume | test_fingerprint_identity | passed | 0.0 |
| test_training_resume | test_interrupted_run_resumes_and_never_retrains | passed | 0.6 |
| test_training_resume | test_fingerprint_collision_refused_and_leakage_refused | passed | 0.1 |
| test_training_resume | test_scaler_is_fitted_on_training_rows_only | passed | 0.0 |
| test_training_resume | test_r1_checkpoint_reuse_checks | passed | 0.0 |

## What these tests cannot show

* No real ECG data were available in the build environment. Every pipeline step ran on synthetic
  WFDB records and synthetic R1 artefacts (random-weight checkpoints, simulated prediction files
  with R1's naming and keys). The real R1 split files (aggregation_split.json, swap_split.json, CV
  folds), R1's hyper-parameter record, prediction/checkpoint indexes and R1's result tables were
  used as fixtures, so the INCART-overlap audit (16 of 22 test patients) and the Table 11 counts
  were verified on R1's real records.
* No GPU was available: AMP, CUDA out-of-memory handling and GPU batch sizing are implemented but
  were exercised only on CPU (AMP is disabled on CPU by R1's Trainer).
* tmux detachment, survival after SSH disconnect and reboot recovery must be confirmed on the
  workstation (start_background.sh, check_status.sh, resume_pipeline.sh).
* Real-data runtimes, the reproduction of the manuscript beat counts by R2's extraction, PTB-XL
  .mat packaging and the workstation's exact library versions (Python 3.10, PyTorch 2.6) are
  checked by the preflight audit and the integrity audit on the workstation.

