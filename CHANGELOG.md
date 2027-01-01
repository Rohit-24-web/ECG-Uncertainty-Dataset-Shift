# Changelog

All notable releases of `ECG-Uncertainty-Dataset-Shift` are documented here. Previous releases (`v1.0.0`–`v1.0.3`) and their tags are preserved unchanged.

## [2.0.0] - 2027-01-01 (Revision R2 – Major Revision)

**Protocol:** `R2-2026.12.31` (frozen hash `9367620e4a0384053cd550c9b5a4e30799d4503873c609a90dd78eaf534a814a`)  
**Status:** All 11 R2 experiments `VALIDATED`, 24/24 scientific integrity checks passed, 31/31 patient-disjointness checks passed.

### Added
- Complete isolated Revision R2 implementation under `revision_r2/` (with hash-verified `r1_snapshot/` of 46 R1 source files, zero modifications to historical R1 code or results).
- Strict MIT-BIH patient-disjoint protocol (`R2-E1`) excluding records `201` and `202` from training, validation, scaling, early stopping, and evaluation across DS-1→DS-2, swapped DS-2→DS-1, and DS-1 5-fold CV (all 8 arms: 5 priority + 3 extended).
- Patient-disjoint INCART aggregation (`R2-E2`) using WFDB header patient IDs cross-checked against PhysioNet's official `files-patients-diagnoses.txt` (75/75 header-confirmed; 39 train / 6 val / 30 test records across 16 / 3 / 13 patients; zero overlap).
- Nested 5×3 patient-grouped cross-validation (`R2-E3`, labeled `EXPLORATORY`) independently re-tuning an 8-configuration search space with `201`/`202` excluded.
- Dedicated familiar-versus-unseen patient detection experiment (`R2-E4`) with 60%/30s-guard/30% segment-local processing across two patient splits, 8 detectors, and unmatched plus normal-beats-only contrasts.
- Patient-cluster bootstrap engine (`R2-E5`, 5,000 replicates, seed `20261231`) with exact vectorised replicate statistics, seed-conditional and hierarchical intervals (never averaging CI endpoints), joint/paired resampling, Hall–Wilson null-shift two-sided tests with Holm correction, explicit estimands, and documented missing-class handling.
- Corrected shift ladder (`R2-E6`) separating preprocessing sensitivity, held-out cohort heterogeneity (renamed DS-2 halves), familiar-versus-unseen detection, and cross-database separation.
- Machine-counted RR and context comparisons (`R2-E7`) resolving the Table 11 discrepancy directly from R1 and R2 tables without equivalence claims.
- One-to-one deterministic R-peak matching (`R2-E8`, 150 ms tolerance), canonical beat IDs, common matched-beat classification (`AA`/`AD`/`DD`), and common extraction pipeline including PTB-XL detection coverage.
- Integrity audit suite (`R2-E9`, 24/24 checks passing) and automated report/figure generation.
- Lightweight R2 summary tables under `results/revision_r2_tables/` and figures under `results/revision_r2_figures/`.
- Portable environment configuration (`revision_r2/configs/r2_config.yaml`, `revision_r2/scripts/common.sh`) with opt-in `ECG_PRELOAD_LIBEXPAT=1` workaround.
- Explicit CC BY 4.0 license file (`LICENSE_RESULTS_CC_BY_4.0.txt`) alongside MIT `LICENSE`.
- `CHANGELOG.md` and `RELEASE_NOTES_v2.0.0.md`.

### Changed
- Updated `PROJECT_VERSION`, `CITATION.cff`, `README.md`, `REPRODUCIBILITY.md`, `DATASET_SOURCES.md`, and `.gitignore` for Revision R2 (`v2.0.0`).
- Historical R1 results (`results/round1_to_4_tables/`, `results/revision_r1_tables/`) are preserved intact and clearly marked as historical / superseded where patient overlap or CI-endpoint averaging occurred.

### Reporting Corrections & Disclosures (No Numerical Changes)
- Corrected the family description string for the 5 `r1_E3_swap_ds1_paired.csv` rows in `results/revision_r2_tables/r2_table11_audit.csv` and `results/revision_r2_tables/r2_rr_context_comparisons.csv` from `"8 comparisons, Holm over 8"` to `"7 comparisons, Holm over 7"` (matching the 7 actual rows in `r1_E3_swap_ds1_paired.csv`; original executed `e7_rr_context.py` and frozen protocols preserved verbatim; all numbers, p-values, and CIs unchanged).
- Documented the separate deterministic bootstrap draw difference for nested-CV `E_ctx_causal` vs. `C_rr_causal` (`R2-E3` `p_holm = 0.9484103` vs. `R2-E7` `p_holm = 0.9172166`, identical point estimates; distinct `zlib.crc32`-derived RNG seeds from `ctx.boot_seed(*key, family)`). Identified `R2-E7` (`r2_rr_context_comparisons.csv`) as the source for manuscript Table 12.

### Excluded from Public Release
- Internal agent prompt file, internal author manuscript edit checklist, workstation-specific artifact inventory paths, large prediction archives (`.npz`, `.csv.gz`, hosted on Figshare), model checkpoints (`.pt`), raw ECG waveforms, credentials, and private notes.

## [1.0.3] - 2026-12-18 (Revision R1)
- Synchronized confirmed Confound-Aware manuscript title and Figshare links (`10.6084/m9.figshare.35364391.v1`).

## [1.0.2] - 2026-12-18
- Documented 52 verified Figshare R1 prediction sub-archives and reconstruction tools.

## [1.0.1] - 2026-12-18
- Referenced Figshare dataset `35364391`.

## [1.0.0] - 2026-12-18
- Initial public release of ECG uncertainty & dataset shift reproducibility code and R1 summary tables.
