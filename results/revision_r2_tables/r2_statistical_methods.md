# R2 statistical methods

This file is copied into every run as `tables/r2_statistical_methods.md`, with the run's
parameters appended. The code is `src/ecg_r2/bootstrap.py` and `src/ecg_r2/metrics.py`; the
tests that check it against direct calculations are in `tests/test_bootstrap_metrics.py`.

## Unit of resampling (clusters)

| Database | Cluster | Source |
|---|---|---|
| MIT-BIH | patient: each record, except records 201 and 202, which form one cluster | PhysioNet MIT-BIH directory |
| INCART | patient number stated in each WFDB header (`# patient N`), cross-checked with PhysioNet's `files-patients-diagnoses.txt`; disagreement stops the run | headers + official table |
| SVDB | record (no patient identifiers are published; disclosed as `grouping_unit = record`) | |
| PTB-XL | `patient_id` from `ptbxl_database.csv` when present, otherwise record (disclosed) | |

No identity is inferred from record numbers, age, sex, diagnoses or waveform similarity.
Beats and seeds are never treated as independent units.

## Replicates

Each replicate draws K clusters with replacement from the K clusters of the evaluation set.
A cluster drawn m times contributes all its beats m times (integer weights). Statistics are
computed exactly from cached per-cluster quantities:

* AUROC: for every pair (reference cluster a, shifted cluster b) the Mann-Whitney count
  U[a, b] (ties count one half) is computed once. With replicate weights w and v,
  AUROC* = (w' U v) / ((w . n_ref)(v . n_shift)). This equals the AUROC of the concatenated
  resampled beats (verified beat for beat in the tests).
* Confusion-matrix metrics: per-cluster confusion matrices C_k; a replicate's confusion matrix
  is the weighted sum. Macro-F1, balanced accuracy, accuracy and per-class sensitivity, PPV and
  F1 follow.

The default is 5000 replicates (configurable; final runs refuse fewer than 2000).

## Several training seeds

All seeds of one model are evaluated on the same beats, so every replicate uses the SAME
resampled clusters for every seed.

* Primary interval (seed-conditional): in each replicate the metric is recomputed for each
  seed and averaged over seeds; the 2.5th and 97.5th percentiles of these replicate means form
  the 95 % interval. It conditions on the observed training seeds.
* Secondary interval (hierarchical): seeds are also resampled with replacement in each
  replicate (columns `*_ci_hier_*`), which adds training-seed variability.
* Seed-specific interval endpoints are never averaged. (R1's Table 15 did this; R2 replaces
  it, see `r2_original_vs_corrected_results.csv`.)

## Designs

* Independent groups (reference and shifted sets from different patients: DS-2 vs INCART,
  DS-2 halves, familiar vs unseen patients): the two sides are resampled independently.
* Matched conditions (the same recordings under two preprocessing pipelines): only beats
  present under both pipelines are compared (common beat identities), and the same patient
  draw is applied to both sides (joint resampling). Beat availability is reported separately.
* Paired model comparisons (two arms on the same beats): runs are aligned by beat identity
  (database | record | annotation sample | annotation index), true labels are verified equal,
  and the same replicate clusters are used for both arms; seeds are paired by index. R1
  prediction files have no beat identities; there pairing is at the patient level after checking
  that both arms contain the same records with the same per-record label counts.
* Paired detector comparisons on identical samples: the AUROC difference is computed within
  each replicate.

## Tests and multiplicity

Two-sided p-values use the bootstrap null-shift test (Hall and Wilson, 1991): under
H0: delta = 0 the distribution of (delta_hat - delta) is approximated by (delta* - delta_hat),
so p = (1 + #{|delta*_b - delta_hat| >= |delta_hat|}) / (B + 1). This is a test of a
difference, not of equivalence: a non-significant result is reported as such and never as
evidence of equivalence or non-inferiority (no equivalence margin was pre-specified, so none is
tested). Holm's step-down correction is applied within pre-specified families: the five RR and
context comparisons within each (protocol, evaluation set); the aggregation comparisons within
each evaluation set; detector-versus-MSP comparisons within each analysis; the three
matched-beat conditions within each database and arm.

Effect sizes are reported as differences in macro-F1 or AUROC with their intervals, together
with the number of independent clusters, beats and seeds.

## Estimands (stated in every table)

* `macro_f1` (primary): mean over training seeds of the macro-F1 of the confusion matrix pooled
  over all evaluation beats.
* `macro_f1_pooled_seeds`: macro-F1 of the confusion matrix pooled over beats and seeds.
* `macro_f1_patient_mean`: mean over patients of the per-patient macro-F1, averaged over seeds.

## Missing classes

Sensitivity of a class is undefined without true beats of that class; PPV is undefined when it
is never predicted. F1 is 0 when the class has true beats or predictions but no true positive,
and undefined when it has neither. Macro-F1 averages the defined per-class values. Replicates
in which a class has no true beats are counted (`reps_missing_N/S/V/F` in
`r2_bootstrap_diagnostics.csv`); per-class intervals use only replicates where the value is
defined (`*_n_valid`). R1's convention (undefined counted as 0) is reported as
`macro_f1_r1conv` for comparison.

## Assumptions and limits

Percentile intervals with 13 to 22 clusters are approximate and can be slightly
anti-conservative; the null-shift test assumes that the shape of the bootstrap distribution
approximates the null distribution. Results are conditional on the tested models, datasets,
detectors and preprocessing conditions.


## Parameters of this run

- bootstrap replicates: 5000
- confidence level: 0.95
- bootstrap seed: 20261231
- seeds: main 10, CV 3, auxiliary 5
- smoke test (synthetic data): False
