# R2 limitations (scientific)

1. Records 201 and 202 are the only same-subject pair documented for MIT-BIH; no other identity is
   inferred. SVDB publishes no patient identifiers, so its records are the resampling unit (an
   unknown number of subjects may contribute several records). PTB-XL uses patient_id only when
   ptbxl_database.csv is available; otherwise records.
2. The context models were designed after an earlier DS-2 error analysis. Strict protocols and
   nested CV do not remove that history: context findings remain EXPLORATORY, and DS-2 cannot be
   described as untouched by model development.
3. Familiar-versus-unseen (R2-E4) compares later segments of training patients with the same
   segments of other patients. Residual confounders: rhythm content changing within a recording,
   recording-session effects, clinical composition of DS-1 vs DS-2 (split A), class composition
   (addressed only by the normal-beat analysis), and finite numbers of patients. It is not pure
   identity detection and does not isolate a causal patient effect.
4. The primary intervals condition on the observed training seeds; hierarchical intervals are
   reported as a sensitivity analysis. Bootstrap intervals with 13-22 patient clusters are
   approximate; percentile intervals can be anti-conservative with few clusters.
5. The bootstrap null-shift test assumes the shape of the bootstrap distribution approximates
   the null distribution of the statistic; with few clusters p-values are approximate.
6. Matched-beat classification (R2-E8) uses beats that the detector found; it is not end-to-end
   performance. Detection coverage is reported separately.
7. Preprocessing variants change one step at a time, for two model arms and the tested detectors;
   no conclusion extends to other pipelines, models or detectors, and AUROCs of different
   comparisons are not subtracted.
8. Non-significant differences are not evidence of equivalence; no equivalence margin was
   pre-specified, so none is tested.
9. Hyper-parameters of the main models are R1's (selected on DS-1 validation in earlier rounds,
   a set that contained record 201); the strict test set excludes 202, so this does not leak
   into strict test results, but it is disclosed.
10. Resumed training does not restore the data-loader random state; a run interrupted and resumed
    can differ slightly from an uninterrupted one (the run's metadata records resumptions).
