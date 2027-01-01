# Release Notes — `v2.0.0` (Revision R2)

**Manuscript:** *What Do Uncertainty Scores Detect Under ECG Dataset Shift? A Confound-Aware Benchmark of Uncertainty and Feature-Space Detectors*  
**Journal:** MDPI *Machine Learning and Knowledge Extraction* (MAKE), Manuscript ID `make-4730214` (Major Revision R2; **not yet accepted or published**)  
**Authors:** Rohit P, Rithikkaa S. J., Amirthalakshmi T. M., Rahul S. G.  
**Affiliation:** Department of Electronics and Communication Engineering, Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Chennai, India  
**Frozen Protocol:** `R2-2026.12.31` (SHA-256 `9367620e4a0384053cd550c9b5a4e30799d4503873c609a90dd78eaf534a814a`)  
**Companion Figshare Dataset:** Item `35364391` (`https://doi.org/10.6084/m9.figshare.35364391`) — historical R1 preserved at `.v1` (`https://doi.org/10.6084/m9.figshare.35364391.v1`).

## Preservation of Previous Releases

All previous GitHub tags and releases (`v1.0.0`–`v1.0.3`), all historical R1 source code, and all R1 tables (`results/round1_to_4_tables/`, `results/revision_r1_tables/`) are preserved intact without rewriting Git history.

## What Is New in `v2.0.0`

- **All 11 Revision R2 experiments `VALIDATED`**, **24/24 scientific integrity checks passed**, **31/31 patient-disjointness checks passed** (0 failed, 0 partial).
- **Strict MIT-BIH protocol (`R2-E1`):** Excludes records `201` and `202` (same subject) everywhere (training, validation, scaling, early stopping, evaluation). DS-2 strict macro-F1 (10 seeds, 5,000 patient-cluster bootstrap replicates):
  - `A_wave`: `0.423 [0.359, 0.463]`
  - `B_rr8`: `0.513 [0.467, 0.544]`
  - `C_rr_causal`: `0.469 [0.426, 0.531]`
  - `D_ctx_full_rr8`: `0.523 [0.457, 0.559]`
  - `E_ctx_causal`: `0.529 [0.458, 0.594]`
- **Patient-disjoint INCART aggregation (`R2-E2`):** Corrected partition `39` train / `6` val / `30` test records (`16` / `3` / `13` patients; zero overlap), superseding R1's record-level `37/3/35` split (which shared 16 of 22 test patients with train/val).
- **Nested 5×3 patient-grouped CV (`R2-E3`, `EXPLORATORY`):** Pooled out-of-fold macro-F1 — `A_wave`: `0.384 [0.311, 0.466]`, `B_rr8`: `0.523 [0.420, 0.622]`, `C_rr_causal`: `0.566 [0.439, 0.635]`, `D_ctx_full_rr8`: `0.530 [0.459, 0.598]`, `E_ctx_causal`: `0.521 [0.458, 0.582]`.
- **Familiar vs. unseen patients (`R2-E4`):** Segment-local 60% / 30 s guard / 30% evaluation across two patient splits and 8 detectors. Unmatched kNN AUROC — `A_wave` split A: `0.746 [0.660, 0.823]`, split B: `0.711 [0.601, 0.808]`.
- **Corrected statistics (`R2-E5`):** 5,000 patient-cluster bootstrap replicates (seed `20261231`), exact vectorised replicate statistics, seed-conditional and hierarchical intervals (never averaging CI endpoints), Hall–Wilson null-shift tests with Holm correction, explicit estimands, and documented missing-class convention.
- **One-to-one R-peak matching (`R2-E8`):** 150 ms tolerance, canonical beat identities, separate detection coverage and matched-beat classification on common matched beats: strict DS-2 `46,587`, INCART `108,735`, SVDB `116,353`.
- **RR and context counts (`R2-E7`):** Machine-counted per comparison per protocol; resolves Table 11 (`R1_tables_as_published`: causal context `2/5`, full context `3/5` incl. INCART).

## Required Scientific Disclosures

1. The strict R2 protocol excluded MIT-BIH records `201` and `202` everywhere.
2. The original R1 INCART dataset aggregation used a record-level partition that included patient overlap (`16/22` test patients shared with train/val).
3. The corrected R2 INCART evaluation uses patient-disjoint partitions (`39/6/30` records, `16/3/13` patients, zero overlap).
4. Some fixed base hyperparameters originated from previous development (`hpo_ds12_best.json`) involving record `201` in validation.
5. Nested 5×3 CV (`R2-E3`) independently re-tuned the tested hyperparameters with `201` and `202` excluded.
6. Context-model findings remain `EXPLORATORY` because the original architecture was motivated by earlier DS-2 error analysis.
7. Patient-level cluster resampling is used where patient identifiers are available (`mitdb` with `201`/`202` merged; `incartdb` verified headers).
8. SVDB and the executed PTB-XL packaging use record-level grouping (`grouping_unit = record`) where verified patient IDs were unavailable.
9. Matched-beat classification (`R2-E8`) is reported separately from end-to-end R-peak detection performance.
10. Non-significant differences do **not** establish equivalence or non-inferiority (no equivalence margin was pre-specified).
11. Historical multi-architecture benchmark tables were not all retrained under strict R2 partitions.
12. This research has **not** undergone clinical validation and must **not** be represented as a deployable diagnostic system.

## Companion Prediction Archives

Large beat-level prediction arrays (`595` `.npz` prediction files, `40` detector score `.npz` files, `r2_nested_cv_predictions.csv.gz`, and `r2_common_beat_manifest.csv.gz`) are hosted on Figshare (`https://doi.org/10.6084/m9.figshare.35364391`), not on GitHub.

## Verification Scope

All Revision R2 model training and GPU experiments were executed on a Linux workstation (Python `3.10.12`, PyTorch `2.6.0+cu124`, NVIDIA RTX 3070 8 GB). Packaging, archive checksum verification, prediction-array validation, sanitization, and documentation updates for `v2.0.0` were performed locally on Windows; full GPU retraining was **not** re-run during release preparation.

## Pre-Publication Reporting Corrections & Notes

1. **Historical swapped R1 family-label correction (no numerical change):** The original `r1_E3_swap_ds1_paired.csv` contains **7** comparisons (not 8; the other four R1 paired tables — `r1_E1_cv_cvtest_paired.csv`, `r1_E2_ds12_ds2_paired.csv`, `r1_E2_ds12_incart_paired.csv`, and `r1_E2_ds12_svdb_paired.csv` — each contain 8 comparisons). The family description string in the 5 `r1_E3_swap_ds1_paired.csv` rows of `results/revision_r2_tables/r2_table11_audit.csv` (lines 22–26) and `results/revision_r2_tables/r2_rr_context_comparisons.csv` (lines 77–81) was corrected from `"8 comparisons, Holm over 8"` to `"7 comparisons, Holm over 7"`. All numerical values, p-values, confidence intervals, and experimental outcomes are unchanged (for example, `p_value = 0.0005` already had `p_holm = 0.0035 = 7 × 0.0005`). The original executed source (`revision_r2/experiments/e7_rr_context.py`, line 56) and frozen protocols are preserved verbatim for auditability.
2. **Nested-CV bootstrap seed disclosure (`E3` vs. `E7`, manuscript Table 12):** For the `EXPLORATORY` nested-CV paired comparison `E_ctx_causal` vs. `C_rr_causal` (`49,042` beats, `21` patient clusters, `3` seeds, `5,000` bootstrap replicates), point estimates are identical (`macro_f1_a = 0.521099`, `macro_f1_b = 0.565921`, `difference = -0.044821`), while Holm-adjusted p-values differ slightly because `E3` (`family="E3 nested CV comparisons"`) and `E7` (`family="R2 nested CV"`) derive distinct deterministic bootstrap RNG seeds via `ctx.boot_seed(*key, family)` (base seed `20261231`, `zlib.crc32` hash):
   - `R2-E3` (`r2_nested_cv_summary.csv`): `95% CI [-0.1040, 0.0603]`, `p = 0.3161368`, **`p_holm = 0.9484103`** (`not significant`).
   - `R2-E7` (`r2_rr_context_comparisons.csv`): `95% CI [-0.1032, 0.0585]`, `p = 0.3057389`, **`p_holm = 0.9172166`** (`not significant`).
   - **Manuscript Table 12 source:** `R2-E7` (`r2_rr_context_comparisons.csv`). Neither result establishes equivalence or non-inferiority.
