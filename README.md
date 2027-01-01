# What Do Uncertainty Scores Detect Under ECG Dataset Shift? A Confound-Aware Benchmark of Uncertainty and Feature-Space Detectors

**Manuscript Status:** Under major revision (Manuscript ID: `make-4730214`, *Machine Learning and Knowledge Extraction*, MDPI; **not yet accepted or published**)  
**Authors:** Rohit P, Rithikkaa S. J., Amirthalakshmi T. M., Rahul S. G.  
**Affiliation:** Department of Electronics and Communication Engineering, Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Chennai, India  
**Current Release:** `v2.0.0` (Revision R2, frozen protocol `R2-2026.12.31`)  
**Previous Release (Preserved):** [`v1.0.3`](https://github.com/Rohit-24-web/ECG-Uncertainty-Dataset-Shift/releases/tag/v1.0.3) (Revision R1)  
**Companion Figshare Dataset:** https://doi.org/10.6084/m9.figshare.35364391 *(Figshare item `35364391`; historical R1 preserved at [`.v1`](https://doi.org/10.6084/m9.figshare.35364391.v1))*

---

## R1 Historical vs. R2 Corrected Results

This repository preserves **both** Revision R1 (`v1.0.3`) and Revision R2 (`v2.0.0`) side by side so that every historical result remains traceable and every correction is transparent:

| Aspect | Historical Revision R1 (`v1.0.3`, superseded where noted) | Corrected Revision R2 (`v2.0.0`, **current**) |
|---|---|---|
| **Location in repo** | `src/`, `experiments/`, `revision_r1/`, `results/round1_to_4_tables/`, `results/revision_r1_tables/` | `revision_r2/`, `results/revision_r2_tables/`, `results/revision_r2_figures/` |
| **MIT-BIH records `201`/`202`** | `201` in DS-1 validation, `202` in DS-2 test (same subject) | **Strict protocol (`R2-E1`):** both `201` and `202` excluded everywhere |
| **INCART aggregation split** | Record-level `37/3/35` (shared `16/22` test patients; **superseded**) | **Patient-disjoint (`R2-E2`):** `39/6/30` records (`16/3/13` patients; **zero overlap**) |
| **Context model validation** | Fixed hyperparameters from earlier DS-1 CV | **Nested 5×3 patient-grouped CV (`R2-E3`, labeled `EXPLORATORY`)** |
| **Patient-shift control** | DS-2 halves comparison | **Dedicated familiar-vs-unseen (`R2-E4`)**; DS-2 halves renamed held-out cohort heterogeneity |
| **Bootstrap statistics** | Record-level; 2,000/1,000 reps; Table 15 averaged CI endpoints | **Patient-cluster bootstrap (`R2-E5`)**, 5,000 reps, exact replicate means (never averaged endpoints), Hall–Wilson null-shift + Holm |
| **R-peak matching** | Non-one-to-one in places; no canonical beat IDs | **One-to-one matching (`R2-E8`)**, 150 ms tolerance, canonical beat IDs, common matched beats |
| **Integrity status** | R1 checks | **All 11 R2 experiments `VALIDATED`**, **24/24 integrity checks**, **31/31 disjointness checks** |

---

## Key Verified Revision R2 Findings

All numbers below come directly from `results/revision_r2_tables/` (5,000 patient-cluster bootstrap replicates, seed `20261231`):

- **Strict MIT-BIH DS-2 macro-F1 (`R2-E1`, 10 seeds, `201`/`202` excluded):**
  - Waveform (`A_wave`): `0.423 [0.359, 0.463]`
  - Non-causal RR (`B_rr8`): `0.513 [0.467, 0.544]`
  - Causal RR (`C_rr_causal`): `0.469 [0.426, 0.531]`
  - Full context (`D_ctx_full_rr8`): `0.523 [0.457, 0.559]`
  - Causal context (`E_ctx_causal`): `0.529 [0.458, 0.594]`
- **Patient-disjoint INCART aggregation (`R2-E2`, 39/6/30 records, 0 patient overlap):**
  - `C_rr_causal` DS-1+INCART − DS-1 only: `incart_test` `+0.017 [-0.021, 0.055]` (Holm `p = 0.417`), `ds2_strict` `+0.011 [-0.017, 0.046]` (Holm `p = 0.480`), `svdb_all` `-0.041 [-0.067, -0.016]` (Holm `p = 0.002`).
  - `E_ctx_causal` DS-1+INCART − DS-1 only: `incart_test` `+0.016 [-0.013, 0.036]` (Holm `p = 0.417`), `ds2_strict` `+0.053 [-0.004, 0.084]` (Holm `p = 0.103`), `svdb_all` `+0.025 [-0.001, 0.050]` (Holm `p = 0.052`).
- **Nested 5×3 CV (`R2-E3`, `EXPLORATORY`, pooled out-of-fold macro-F1):**
  - `A_wave`: `0.384 [0.311, 0.466]` | `B_rr8`: `0.523 [0.420, 0.622]` | `C_rr_causal`: `0.566 [0.439, 0.635]` | `D_ctx_full_rr8`: `0.530 [0.459, 0.598]` | `E_ctx_causal`: `0.521 [0.458, 0.582]`
- **Familiar vs. unseen patients (`R2-E4`, unmatched kNN AUROC):**
  - `A_wave` split A: `0.746 [0.660, 0.823]` | `A_wave` split B: `0.711 [0.601, 0.808]`
  - `C_rr_causal` split A: `0.730 [0.634, 0.814]` | `C_rr_causal` split B: `0.749 [0.655, 0.834]`
- **One-to-one R-peak matching (`R2-E8`, common matched beats; separate from end-to-end detection):**
  - Strict DS-2: `46,587` beats (MIT-BIH sensitivity `0.9701`, PPV `0.9963`)
  - INCART: `108,735` beats (sensitivity `0.9644`, PPV `0.9928`)
  - SVDB: `116,353` beats (sensitivity `0.9941`, PPV `0.9944`)

- **RR and context reporting notes:** Historical `r1_E3_swap_ds1_paired.csv` contains **7** comparisons (family label corrected from `8` to `7` in `r2_table11_audit.csv` and `r2_rr_context_comparisons.csv`; zero numerical changes; original executed source preserved). For `EXPLORATORY` nested-CV `E_ctx_causal` vs. `C_rr_causal`, `R2-E3` (`p_holm = 0.9484103`) and `R2-E7` (`p_holm = 0.9172166`) share identical point estimates (`diff = -0.044821`) but use separate deterministic bootstrap RNG draws; **`R2-E7` (`r2_rr_context_comparisons.csv`) is the source for manuscript Table 12.**

Full report: [`results/revision_r2_tables/r2_final_results_report.md`](results/revision_r2_tables/r2_final_results_report.md).

---

## Repository Structure

```
revision_r2/                      # Isolated Revision R2 implementation (v2.0.0)
  run_r2.py                       # Main CLI runner (audit/smoke_test/required/extended/full/resume/verify/package)
  ecg_revision_r2_master.ipynb    # Master notebook (copy in notebooks/)
  configs/r2_config.yaml          # Configurable, env-overridable paths & protocol settings
  src/ecg_r2/                     # Core library (patients, splits, matching, beats, features, bootstrap, metrics, detectors, training, integrity)
  experiments/                    # p_protocol, e0_preflight, e1..e9
  r1_snapshot/                    # Hash-verified read-only snapshot of 46 R1 source files
  scripts/                        # Portable shell helpers (opt-in libexpat workaround)
  tests/                          # Pytest suite + real R1 split/table fixtures
results/
  revision_r2_tables/             # Sanitized R2 summary CSV/JSON/MD & LaTeX tables
  revision_r2_figures/            # R2 PDF + PNG figures + figure_sources.json
  revision_r1_tables/             # Historical R1 tables (preserved)
  round1_to_4_tables/             # Historical Rounds 1–4 tables (preserved)
src/, experiments/, revision_r1/, configs/, tests/   # Historical R1 codebase (preserved)
```

Large `.npz` and `.csv.gz` prediction archives are **not** stored on GitHub; they are hosted on Figshare (`https://doi.org/10.6084/m9.figshare.35364391`).

---

## Scientific Disclosures & Limitations

1. The strict R2 protocol excluded MIT-BIH records `201` and `202` everywhere.
2. The original R1 INCART dataset aggregation used a record-level partition containing patient overlap (`16/22` test patients shared).
3. The corrected R2 INCART evaluation uses patient-disjoint partitions (`39/6/30` records, `16/3/13` patients, zero overlap).
4. Some fixed base hyperparameters originated from prior development involving record `201` in DS-1 validation.
5. Nested 5×3 CV (`R2-E3`) independently re-tuned the tested hyperparameters with `201`/`202` excluded.
6. Context-model findings remain `EXPLORATORY` because the original architecture was motivated by earlier DS-2 error analysis.
7. Patient-level cluster resampling is used where patient identifiers are available (`mitdb`, `incartdb`).
8. SVDB and the executed PTB-XL packaging use record-level grouping (`grouping_unit = record`) where verified patient IDs were unavailable.
9. Matched-beat classification is reported separately from end-to-end R-peak detection performance.
10. Non-significant differences do **not** establish equivalence or non-inferiority.
11. Historical multi-architecture benchmark tables were not all retrained under strict R2 partitions.
12. This research has **not** undergone clinical validation and must **not** be represented as a deployable diagnostic system.

---

## Quick Start & Reproducibility

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dataset download instructions, environment configuration, preflight checks, required/extended execution, resume, statistics-only reproduction, and Figshare reconstruction. See [DATASET_SOURCES.md](DATASET_SOURCES.md) for upstream dataset licenses.

## Citation & Licences

See [CITATION.cff](CITATION.cff), [CHANGELOG.md](CHANGELOG.md), and [RELEASE_NOTES_v2.0.0.md](RELEASE_NOTES_v2.0.0.md).
- **Author-owned source code:** MIT License ([LICENSE](LICENSE)).
- **Author-owned results, tables, figures & documentation:** CC BY 4.0 ([LICENSE_RESULTS_CC_BY_4.0.txt](LICENSE_RESULTS_CC_BY_4.0.txt)).
- **Third-party ECG datasets:** Governed by their respective upstream licenses ([DATASET_SOURCES.md](DATASET_SOURCES.md)); no raw ECG waveforms are redistributed.
