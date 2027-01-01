# Revision R2: results report

Generated 2026-12-31 20:23:19 from the tables in <ECG_PROJECT_DIR>/outputs/revision_r2/tables. Every number below is read from those tables; 'NA' or NOT COMPUTED marks results that do not exist yet.

## 1. Strict MIT-BIH protocol (Reviewer 1, comment 1)

- A_wave: R1_original 0.424 [0.359, 0.464]; R1_test_only_excl202 0.424 [0.357, 0.464]; R2_strict 0.423 [0.359, 0.463]
- B_rr8: R1_original 0.506 [0.462, 0.535]; R1_test_only_excl202 0.513 [0.470, 0.543]; R2_strict 0.513 [0.467, 0.544]
- C_rr_causal: R1_original 0.471 [0.428, 0.525]; R1_test_only_excl202 0.472 [0.430, 0.531]; R2_strict 0.469 [0.426, 0.531]
- D_ctx_full_rr8: R1_original 0.530 [0.468, 0.561]; R1_test_only_excl202 0.537 [0.478, 0.567]; R2_strict 0.523 [0.457, 0.559]
- E_ctx_causal: R1_original 0.531 [0.464, 0.584]; R1_test_only_excl202 0.530 [0.463, 0.591]; R2_strict 0.529 [0.458, 0.594]
- F_rr_causal_shuffled: R1_original 0.441 [0.384, 0.474]; R1_test_only_excl202 0.441 [0.381, 0.475]; R2_strict 0.422 [0.364, 0.467]
- G_wave_pwave: R1_original 0.431 [0.388, 0.475]; R1_test_only_excl202 0.434 [0.391, 0.481]; R2_strict 0.434 [0.391, 0.480]
- H_rr_causal_pwave: R1_original 0.484 [0.433, 0.547]; R1_test_only_excl202 0.484 [0.429, 0.553]; R2_strict 0.473 [0.413, 0.547]

Paired on identical evaluation patients (R2 strict model minus R1 model):

- ds2_strict A_wave: -0.001 [-0.005, 0.004], p = 0.7187, Holm p = 1.0000
- ds2_strict B_rr8: -0.000 [-0.005, 0.004], p = 0.8852, Holm p = 1.0000
- ds2_strict C_rr_causal: -0.003 [-0.010, 0.004], p = 0.3383, Holm p = 1.0000
- ds2_strict D_ctx_full_rr8: -0.014 [-0.028, -0.000], p = 0.0466, Holm p = 0.2330
- ds2_strict E_ctx_causal: -0.001 [-0.008, 0.005], p = 0.7239, Holm p = 1.0000
- ds1_strict A_wave: -0.012 [-0.028, 0.001], p = 0.0968, Holm p = 0.3871
- ds1_strict B_rr8: 0.027 [-0.003, 0.064], p = 0.1144, Holm p = 0.3871
- ds1_strict C_rr_causal: -0.004 [-0.019, 0.007], p = 0.4675, Holm p = 0.9350
- ds1_strict D_ctx_full_rr8: -0.026 [-0.036, -0.007], p = 0.0032, Holm p = 0.0160
- ds1_strict E_ctx_causal: -0.002 [-0.018, 0.028], p = 0.8880, Holm p = 0.9350
- cv_oof_strict A_wave: -0.009 [-0.050, 0.024], p = 0.6277, Holm p = 0.7067
- cv_oof_strict B_rr8: 0.128 [-0.020, 0.190], p = 0.0670, Holm p = 0.3349
- cv_oof_strict C_rr_causal: 0.069 [-0.046, 0.129], p = 0.1714, Holm p = 0.5141
- cv_oof_strict D_ctx_full_rr8: 0.068 [-0.007, 0.136], p = 0.0788, Holm p = 0.3349
- cv_oof_strict E_ctx_causal: 0.035 [-0.040, 0.089], p = 0.3533, Holm p = 0.7067

## 2. Patient-disjoint INCART aggregation (comment 1)

- C_rr_causal: DS-1+INCART minus DS-1 only on incart_test: 0.017 [-0.021, 0.055], Holm p = 0.4167 (13 patient clusters)
- E_ctx_causal: DS-1+INCART minus DS-1 only on incart_test: 0.016 [-0.013, 0.036], Holm p = 0.4167 (13 patient clusters)
- C_rr_causal: DS-1+INCART minus DS-1 only on ds2_strict: 0.011 [-0.017, 0.046], Holm p = 0.4803 (21 patient clusters)
- E_ctx_causal: DS-1+INCART minus DS-1 only on ds2_strict: 0.053 [-0.004, 0.084], Holm p = 0.1028 (21 patient clusters)
- C_rr_causal: DS-1+INCART minus DS-1 only on svdb_all: -0.041 [-0.067, -0.016], Holm p = 0.0024 (78 patient clusters)
- E_ctx_causal: DS-1+INCART minus DS-1 only on svdb_all: 0.025 [-0.001, 0.050], Holm p = 0.0518 (78 patient clusters)

## 3. Nested cross-validation (comment 2; EXPLORATORY)

- A_wave: pooled out-of-fold macro-F1 0.384 [0.311, 0.466]
- B_rr8: pooled out-of-fold macro-F1 0.523 [0.420, 0.622]
- C_rr_causal: pooled out-of-fold macro-F1 0.566 [0.439, 0.635]
- D_ctx_full_rr8: pooled out-of-fold macro-F1 0.530 [0.459, 0.598]
- E_ctx_causal: pooled out-of-fold macro-F1 0.521 [0.458, 0.582]

## 4. Familiar vs unseen patients (comment 3)

- split A, unmatched, A_wave, msp: AUROC 0.660 [0.571, 0.743]
- split A, unmatched, A_wave, mc_entropy: AUROC 0.662 [0.573, 0.744]
- split A, unmatched, A_wave, knn: AUROC 0.746 [0.660, 0.823]
- split A, unmatched, C_rr_causal, msp: AUROC 0.593 [0.509, 0.675]
- split A, unmatched, C_rr_causal, mc_entropy: AUROC 0.597 [0.513, 0.679]
- split A, unmatched, C_rr_causal, knn: AUROC 0.730 [0.634, 0.814]
- split A, normal_beats_only, A_wave, msp: AUROC 0.655 [0.558, 0.746]
- split A, normal_beats_only, A_wave, mc_entropy: AUROC 0.657 [0.561, 0.748]
- split A, normal_beats_only, A_wave, knn: AUROC 0.765 [0.677, 0.846]
- split A, normal_beats_only, C_rr_causal, msp: AUROC 0.609 [0.526, 0.686]
- split A, normal_beats_only, C_rr_causal, mc_entropy: AUROC 0.613 [0.528, 0.691]
- split A, normal_beats_only, C_rr_causal, knn: AUROC 0.760 [0.662, 0.847]
- split B, unmatched, A_wave, msp: AUROC 0.590 [0.486, 0.690]
- split B, unmatched, A_wave, mc_entropy: AUROC 0.591 [0.488, 0.690]
- split B, unmatched, A_wave, knn: AUROC 0.711 [0.601, 0.808]
- split B, unmatched, C_rr_causal, msp: AUROC 0.653 [0.540, 0.759]
- split B, unmatched, C_rr_causal, mc_entropy: AUROC 0.650 [0.543, 0.750]
- split B, unmatched, C_rr_causal, knn: AUROC 0.749 [0.655, 0.834]
- split B, normal_beats_only, A_wave, msp: AUROC 0.597 [0.477, 0.700]
- split B, normal_beats_only, A_wave, mc_entropy: AUROC 0.597 [0.479, 0.701]
- split B, normal_beats_only, A_wave, knn: AUROC 0.730 [0.612, 0.830]
- split B, normal_beats_only, C_rr_causal, msp: AUROC 0.654 [0.531, 0.770]
- split B, normal_beats_only, C_rr_causal, mc_entropy: AUROC 0.653 [0.536, 0.763]
- split B, normal_beats_only, C_rr_causal, knn: AUROC 0.769 [0.677, 0.851]

## 5. RR and context comparisons (comment 5)

- [R1_original_corrected_stats] causal RR vs waveform: significant improvement on 3 of 5 evaluation sets (CV (DS-1 out-of-fold); INCART; SVDB); 2 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_original_corrected_stats] non-causal RR vs causal RR: significant improvement on 0 of 5 evaluation sets; 5 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_original_corrected_stats] causal context vs causal RR: significant improvement on 2 of 5 evaluation sets (SVDB; swap (DS-1)); 3 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_original_corrected_stats] full context vs non-causal RR: significant improvement on 2 of 5 evaluation sets (SVDB; swap (DS-1)); 3 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_original_corrected_stats] full context vs causal context: significant improvement on 1 of 5 evaluation sets (INCART); significantly worse on 1 (SVDB); 3 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_strict] causal RR vs waveform: significant improvement on 3 of 5 evaluation sets (CV (DS-1 out-of-fold); INCART; SVDB); 2 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_strict] non-causal RR vs causal RR: significant improvement on 1 of 5 evaluation sets (DS-2); significantly worse on 1 (SVDB); 3 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_strict] causal context vs causal RR: significant improvement on 2 of 5 evaluation sets (SVDB; swap (DS-1)); 3 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_strict] full context vs non-causal RR: significant improvement on 2 of 5 evaluation sets (SVDB; swap (DS-1)); 3 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_strict] full context vs causal context: significant improvement on 0 of 5 evaluation sets; significantly worse on 1 (SVDB); 4 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_nested_cv] causal RR vs waveform: significant improvement on 1 of 1 evaluation sets (nested CV (DS-1 out-of-fold))
- [R2_nested_cv] non-causal RR vs causal RR: significant improvement on 0 of 1 evaluation sets; 1 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_nested_cv] causal context vs causal RR: significant improvement on 0 of 1 evaluation sets; 1 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_nested_cv] full context vs non-causal RR: significant improvement on 0 of 1 evaluation sets; 1 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R2_nested_cv] full context vs causal context: significant improvement on 0 of 1 evaluation sets; 1 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_tables_as_published (R1 statistics)] causal RR vs waveform: significant improvement on 5 of 5 evaluation sets (CV (DS-1 out-of-fold); DS-2; INCART; SVDB; swap (DS-1))
- [R1_tables_as_published (R1 statistics)] non-causal RR vs causal RR: significant improvement on 0 of 5 evaluation sets; 5 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_tables_as_published (R1 statistics)] causal context vs causal RR: significant improvement on 2 of 5 evaluation sets (SVDB; swap (DS-1)); 3 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_tables_as_published (R1 statistics)] full context vs non-causal RR: significant improvement on 3 of 5 evaluation sets (INCART; SVDB; swap (DS-1)); 2 difference(s) not significant after Holm correction (not evidence of equivalence)
- [R1_tables_as_published (R1 statistics)] full context vs causal context: significant improvement on 1 of 5 evaluation sets (INCART); significantly worse on 1 (SVDB); 3 difference(s) not significant after Holm correction (not evidence of equivalence)

## 6. Shift ladder (comments 4-5)

- preprocessing_sensitivity | default vs filter: none | R1_original A_wave: AUROC 0.514 [0.505, 0.525]
- preprocessing_sensitivity | default vs filter: 1-30 Hz | R1_original A_wave: AUROC 0.471 [0.443, 0.491]
- preprocessing_sensitivity | default vs resampling: linear | R1_original A_wave: AUROC 0.500 [0.499, 0.501]
- preprocessing_sensitivity | default vs normalisation: z-score | R1_original A_wave: AUROC 0.103 [0.090, 0.116]
- preprocessing_sensitivity | default vs window: fixed 1.2 s | R1_original A_wave: AUROC 0.644 [0.586, 0.706]
- preprocessing_sensitivity | default vs R peaks: Pan-Tompkins | R1_original A_wave: AUROC 0.495 [0.482, 0.505]
- heldout_cohort_heterogeneity | DS-2 half A vs half B (different held-out patients) | R1_original A_wave: AUROC 0.489 [0.344, 0.637]
- cross_database | DS-2 vs INCART (annotated peaks, same pipeline) | R1_original A_wave: AUROC 0.498 [0.414, 0.579]
- cross_database | DS-2 vs SVDB (annotated peaks, same pipeline) | R1_original A_wave: AUROC 0.574 [0.493, 0.651]
- cross_database | DS-2 vs PTB-XL (detected peaks on BOTH sides, common pipeline) | R1_original A_wave: AUROC 0.390 [0.327, 0.457]
- preprocessing_sensitivity | default vs filter: none | R2_strict A_wave: AUROC 0.518 [0.507, 0.531]
- preprocessing_sensitivity | default vs filter: 1-30 Hz | R2_strict A_wave: AUROC 0.467 [0.433, 0.492]
- preprocessing_sensitivity | default vs resampling: linear | R2_strict A_wave: AUROC 0.500 [0.499, 0.501]
- preprocessing_sensitivity | default vs normalisation: z-score | R2_strict A_wave: AUROC 0.104 [0.091, 0.118]
- preprocessing_sensitivity | default vs window: fixed 1.2 s | R2_strict A_wave: AUROC 0.658 [0.599, 0.719]
- preprocessing_sensitivity | default vs R peaks: Pan-Tompkins | R2_strict A_wave: AUROC 0.489 [0.476, 0.499]
- heldout_cohort_heterogeneity | DS-2 half A vs half B (different held-out patients) | R2_strict A_wave: AUROC 0.457 [0.313, 0.605]
- cross_database | DS-2 vs INCART (annotated peaks, same pipeline) | R2_strict A_wave: AUROC 0.494 [0.410, 0.576]
- cross_database | DS-2 vs SVDB (annotated peaks, same pipeline) | R2_strict A_wave: AUROC 0.577 [0.491, 0.657]
- cross_database | DS-2 vs PTB-XL (detected peaks on BOTH sides, common pipeline) | R2_strict A_wave: AUROC 0.391 [0.329, 0.455]
- preprocessing_sensitivity | default vs filter: none | R1_original C_rr_causal: AUROC 0.511 [0.502, 0.520]
- preprocessing_sensitivity | default vs filter: 1-30 Hz | R1_original C_rr_causal: AUROC 0.475 [0.450, 0.492]
- preprocessing_sensitivity | default vs resampling: linear | R1_original C_rr_causal: AUROC 0.501 [0.500, 0.502]
- preprocessing_sensitivity | default vs normalisation: z-score | R1_original C_rr_causal: AUROC 0.303 [0.270, 0.336]
- preprocessing_sensitivity | default vs window: fixed 1.2 s | R1_original C_rr_causal: AUROC 0.614 [0.564, 0.669]
- preprocessing_sensitivity | default vs R peaks: Pan-Tompkins | R1_original C_rr_causal: AUROC 0.493 [0.476, 0.506]
- heldout_cohort_heterogeneity | DS-2 half A vs half B (different held-out patients) | R1_original C_rr_causal: AUROC 0.443 [0.299, 0.587]
- cross_database | DS-2 vs INCART (annotated peaks, same pipeline) | R1_original C_rr_causal: AUROC 0.474 [0.391, 0.561]
- cross_database | DS-2 vs SVDB (annotated peaks, same pipeline) | R1_original C_rr_causal: AUROC 0.527 [0.437, 0.610]
- preprocessing_sensitivity | default vs filter: none | R2_strict C_rr_causal: AUROC 0.512 [0.503, 0.522]
- preprocessing_sensitivity | default vs filter: 1-30 Hz | R2_strict C_rr_causal: AUROC 0.472 [0.444, 0.490]
- preprocessing_sensitivity | default vs resampling: linear | R2_strict C_rr_causal: AUROC 0.501 [0.500, 0.502]
- preprocessing_sensitivity | default vs normalisation: z-score | R2_strict C_rr_causal: AUROC 0.274 [0.237, 0.314]
- preprocessing_sensitivity | default vs window: fixed 1.2 s | R2_strict C_rr_causal: AUROC 0.614 [0.566, 0.670]
- preprocessing_sensitivity | default vs R peaks: Pan-Tompkins | R2_strict C_rr_causal: AUROC 0.487 [0.471, 0.499]
- heldout_cohort_heterogeneity | DS-2 half A vs half B (different held-out patients) | R2_strict C_rr_causal: AUROC 0.409 [0.267, 0.560]
- cross_database | DS-2 vs INCART (annotated peaks, same pipeline) | R2_strict C_rr_causal: AUROC 0.468 [0.385, 0.553]
- cross_database | DS-2 vs SVDB (annotated peaks, same pipeline) | R2_strict C_rr_causal: AUROC 0.517 [0.428, 0.605]
- familiar_vs_unseen_patient | familiar vs unseen patients, split A, unmatched | R2_dedicated_E4 A_wave: AUROC 0.662 [0.573, 0.744]
- familiar_vs_unseen_patient | familiar vs unseen patients, split A, unmatched | R2_dedicated_E4 C_rr_causal: AUROC 0.597 [0.513, 0.679]
- familiar_vs_unseen_patient | familiar vs unseen patients, split A, normal_beats_only | R2_dedicated_E4 A_wave: AUROC 0.657 [0.561, 0.748]
- familiar_vs_unseen_patient | familiar vs unseen patients, split A, normal_beats_only | R2_dedicated_E4 C_rr_causal: AUROC 0.613 [0.528, 0.691]
- familiar_vs_unseen_patient | familiar vs unseen patients, split B, unmatched | R2_dedicated_E4 A_wave: AUROC 0.591 [0.488, 0.690]
- familiar_vs_unseen_patient | familiar vs unseen patients, split B, unmatched | R2_dedicated_E4 C_rr_causal: AUROC 0.650 [0.543, 0.750]
- familiar_vs_unseen_patient | familiar vs unseen patients, split B, normal_beats_only | R2_dedicated_E4 A_wave: AUROC 0.597 [0.479, 0.701]
- familiar_vs_unseen_patient | familiar vs unseen patients, split B, normal_beats_only | R2_dedicated_E4 C_rr_causal: AUROC 0.653 [0.536, 0.763]

## 7. R-peak matching (comment 6)

- mitdb: sensitivity 0.9701, PPV 0.9963, R1-rule reused annotations 1
- incart: sensitivity 0.9644, PPV 0.9928, R1-rule reused annotations 18
- svdb: sensitivity 0.9941, PPV 0.9944, R1-rule reused annotations 8

Matched-beat classification (common beats; not end-to-end):

- ds2_strict A_wave AA: macro-F1 0.418 [0.345, 0.463] on 46587 beats
- ds2_strict A_wave AD: macro-F1 0.397 [0.332, 0.452] on 46587 beats
- ds2_strict A_wave DD: macro-F1 0.434 [0.385, 0.485] on 46587 beats
- ds2_strict C_rr_causal AA: macro-F1 0.462 [0.407, 0.535] on 46587 beats
- ds2_strict C_rr_causal AD: macro-F1 0.459 [0.396, 0.534] on 46587 beats
- ds2_strict C_rr_causal DD: macro-F1 0.466 [0.413, 0.536] on 46587 beats
- ds2_strict E_ctx_causal AA: macro-F1 0.534 [0.472, 0.596] on 46587 beats
- ds2_strict E_ctx_causal AD: macro-F1 0.531 [0.461, 0.592] on 46587 beats
- ds2_strict E_ctx_causal DD: macro-F1 0.509 [0.429, 0.569] on 46587 beats
- incart_all A_wave AA: macro-F1 0.435 [0.382, 0.479] on 108735 beats
- incart_all A_wave AD: macro-F1 0.438 [0.387, 0.483] on 108735 beats
- incart_all A_wave DD: macro-F1 0.476 [0.434, 0.506] on 108735 beats
- incart_all C_rr_causal AA: macro-F1 0.601 [0.474, 0.664] on 108735 beats
- incart_all C_rr_causal AD: macro-F1 0.583 [0.470, 0.645] on 108735 beats
- incart_all C_rr_causal DD: macro-F1 0.597 [0.500, 0.658] on 108735 beats
- incart_all E_ctx_causal AA: macro-F1 0.611 [0.494, 0.676] on 108735 beats
- incart_all E_ctx_causal AD: macro-F1 0.597 [0.488, 0.669] on 108735 beats
- incart_all E_ctx_causal DD: macro-F1 0.589 [0.490, 0.656] on 108735 beats
- svdb_all A_wave AA: macro-F1 0.324 [0.296, 0.354] on 116353 beats
- svdb_all A_wave AD: macro-F1 0.326 [0.296, 0.359] on 116353 beats
- svdb_all A_wave DD: macro-F1 0.355 [0.321, 0.391] on 116353 beats
- svdb_all C_rr_causal AA: macro-F1 0.457 [0.421, 0.494] on 116353 beats
- svdb_all C_rr_causal AD: macro-F1 0.437 [0.397, 0.480] on 116353 beats
- svdb_all C_rr_causal DD: macro-F1 0.449 [0.408, 0.490] on 116353 beats
- svdb_all E_ctx_causal AA: macro-F1 0.511 [0.477, 0.545] on 116353 beats
- svdb_all E_ctx_causal AD: macro-F1 0.518 [0.481, 0.554] on 116353 beats
- svdb_all E_ctx_causal DD: macro-F1 0.505 [0.466, 0.546] on 116353 beats

## Suggested manuscript text (to be checked by the authors)

Methods (statistics). Confidence intervals were obtained with a patient-cluster bootstrap (MIT-BIH records 201 and 202 treated as one patient; INCART patients from the database headers; SVDB records, as no patient identifiers are published). For results averaged over training seeds, each replicate resampled patients once, recomputed the metric for every seed and averaged them; the interval is the 2.5th-97.5th percentile of these replicate means (conditional on the observed seeds); a hierarchical variant also resampled seeds. Paired comparisons resampled the same patients for both models, and two-sided p-values from the bootstrap null-shift test were Holm-corrected within each evaluation set.

Results and limitations must be written from the numbers above. Unsupported claims to remove:

- Any statement that DS-2 contains only patients unseen during development (202 = 201's subject; 201 was in validation).
- Any statement that the DS-2 halves comparison measures familiar-versus-unseen patient detection.
- Any claim of equivalence, equal effectiveness or non-inferiority based on a non-significant difference.
- 'Context improves on 2 of 5 sets' without naming the comparison (causal vs causal RR) and without the full-context count.
- Any claim that R1's INCART aggregation was evaluated on unseen patients.
- Any universal conclusion that preprocessing or database differences dominate shift, or a share obtained by subtracting AUROCs.
- Any description of matched-beat classification as end-to-end performance.
- Any claim that the context model was validated independently of DS-2 (nested CV is exploratory evidence only).

## Experiment status

```
{
 "R2-E0 preflight": "VALIDATED",
 "R2-P protocol/splits": "VALIDATED",
 "R2-E9 integrity": "VALIDATED",
 "R2-E1 strict MIT-BIH": "VALIDATED",
 "R2-E2 INCART aggregation": "VALIDATED",
 "R2-E8 R-peak": "VALIDATED",
 "R2-E6 shift ladder": "VALIDATED",
 "R2-E7 RR/context": "VALIDATED",
 "R2-E5 statistics": "VALIDATED",
 "R2-E3 nested CV": "VALIDATED",
 "R2-E4 familiar vs unseen": "VALIDATED"
}
```
