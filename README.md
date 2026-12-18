# What Do Uncertainty Scores Detect Under ECG Dataset Shift? A Confound-Controlled, Patient-Independent Benchmark of Uncertainty and Feature-Space Detectors

**Manuscript Status:** Under major revision (Manuscript ID: `make-4730214`, *Machine Learning and Knowledge Extraction*, MDPI; not yet accepted or published)  
**Authors:** Rohit P, Rithikkaa S. J., Amirthalakshmi T. M., Rahul S. G.  
**Affiliation:** Department of Electronics and Communication Engineering, Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Chennai, India  
**Experimental Data & Predictions (Figshare):** https://doi.org/10.6084/m9.figshare.35364391 *(DOI reserved on Figshare draft `35364391`; pending public publication; release v1.0.2)*

---

## 1. Research Objective & Scientific Motivation

Deep neural networks trained on ECG beats report >98% accuracy within standard splits, yet fail silently or degrade sharply on unseen patients and external hospitals. Predictive uncertainty (MC dropout, deep ensembles, Laplace approximations) and feature-space distances (Mahalanobis, kNN, GDA density) are widely expected to flag out-of-distribution inputs, but prior ECG evaluations rarely control for **three nuisance confounders** of cohort-level detection AUROC:
1. **Class composition differences** across databases (minority S, V, F beats carry systematically higher uncertainty than N beats).
2. **Preprocessing mismatches** between pre-segmented benchmarks (Kaggle MIT-BIH mirror) and custom pipelines applied to external databases.
3. **Same-patient train/test overlap**, which makes the reference test set unusually familiar to the model.

This codebase implements a confound-controlled, patient-independent benchmark across four ECG databases, evaluates 11 shift scores plus SNGP, isolates preprocessing vs. patient vs. database shift via a one-factor ablation ("shift ladder"), diagnoses per-record S-beat errors, and evaluates causal vs. non-causal RR-interval and temporal-context models under a frozen revision protocol (`R1-2026.12.03`).

## 2. Key Contributions

- **Confound-controlled shift-detection benchmark:** Evaluates 11 scores from 4 families (softmax outputs, MC dropout, deep ensembles + last-layer Laplace, Mahalanobis/kNN/GDA feature-space detectors) plus SNGP across PTB-XL, INCART, and SVDB alongside class-composition, same-patients preprocessing, familiarity, and unseen-patient controls, plus a one-factor preprocessing shift ladder (`E6`).
- **Patient-independent beat classification with causal RR features (`E1`–`E5`):** Compares causal (past-only) and non-causal RR features, neighbouring-beat context, and a P-wave-inclusive window across 5 patient sets (DS-1 5-fold CV, DS-1→DS-2, swapped DS-2→DS-1, INCART, SVDB) and DS-1+INCART dataset aggregation.
- **Per-record error diagnosis (Round 4):** Traces 81.2% of missed S beats in DS-2 to Record 232 (where 77.6% S-beat prevalence breaks record-level RR normalization) and 93.3% of F beats to Record 213.
- **Selective classification & error detection:** Shows that uncertainty scores still rank misclassified beats above correct beats on INCART and SVDB (`error-detection AUROC` up to `0.94`).

## 3. Supported Datasets & Access

No raw ECG waveforms or third-party dataset files are redistributed here. See [DATASET_SOURCES.md](DATASET_SOURCES.md) for official URLs, download instructions, and verified licences:
- **MIT-BIH Arrhythmia Database (`mitdb`):** PhysioNet (`ODC-By v1.0`) — DS-1/DS-2, DS-1 5-fold CV, swapped DS-2→DS-1, and same-patients preprocessing control. *(Note: records 201 and 202 belong to the same individual across DS-1 and DS-2, as in all standard De Chazal splits.)*
- **St Petersburg INCART (`incartdb`):** PhysioNet (`ODC-By v1.0`) — 75 records from 32 patients (capped at 1,500 beats/record).
- **MIT-BIH Supraventricular (`svdb`):** PhysioNet (`ODC-By v1.0`) — 78 records (capped at 1,500 beats/record).
- **PTB-XL (`ptb-xl`):** PhysioNet (`CC BY 4.0`) — 1,859 records / 9,295 unlabelled Lead II beats for shift detection + 931 normal-sinus-rhythm records for the normal-beats-only contrast.
- **Kaggle MIT-BIH Heartbeat Mirror (`shayanfazeli/heartbeat`):** Kaggle (`Unknown` licence; derived from PhysioNet MIT-BIH/PTB) — same-patient 5-class benchmark.

## 4. Methodology Summary

Full mathematical and implementation details are in [METHODS_DETAILS.md](METHODS_DETAILS.md):
- **Preprocessing:** 4th-order zero-phase Butterworth filter (`0.5–40 Hz`), polyphase resampling to `125 Hz`, `1.2 × record median RR` R-start window zero-padded to `187` samples, per-beat min–max scaling to `[0, 1]`. (Revision arms `G`/`H` also test a `R - 0.5 s` to `R + 1.0 s` P-wave window.)
- **Models:** Classical baselines (Linear SVM, Logistic Regression, Decision Tree, Random Forest, MLP on 27 features), `PlainCNN1D`, `ResNet1D`, `BiLSTM`, `ECGNet`, re-implemented `Kachuee2018` and `Acharya2017`, `SNGP-ResNet1D`, and `RR` / `context` variants.
- **RR features:** Non-causal 8-feature `rr8` (uses `RR_post` and whole-record `RR_avg`) vs. causal 6-feature `rr_causal` (past beats only, 300-beat running median `RR_base`, `0` added RR-feature latency) vs. shuffled-RR null control.
- **Context features (Exploratory Round 4 vs. Frozen Revision R1):**
  - *Round 4 (exploratory on DS-2):* `[x_{i-1}, x_i, x_{i+1}, x̄_i]` + `rr8` (`ctx`), `nbr`, and `tmpl` arms, designed after Round 4 Part A per-record DS-2 error analysis (confirmed by workstation timestamps: Part A `20:33`, Part B `21:36`).
  - *Revision R1 (frozen protocol `R1-2026.12.03`):* Evaluates both `D_ctx_full_rr8` (non-causal) and `E_ctx_causal` (`[x_{i-2}, x_{i-1}, x_i, x̄_i]` + `rr_causal`) on independent patient sets (`E1`–`E5`).
- **Uncertainty & Shift Detectors:** MSP, softmax entropy, energy, MC dropout (20 passes), 5-seed deep ensembles, last-layer Laplace (100 MC weight samples), Mahalanobis, kNN (`k=50`), GDA density, and SNGP.
- **Statistics:** Two-level record-level cluster bootstrap (`2,000` resamples for classification, `1,000` for detection AUROC), Holm–Bonferroni family correction, plus seed-paired `t` / exact Wilcoxon tests.

## 5. Experimental Protocols (`E1`–`E9` & Prior Rounds)

- **Original / Round 2 / Round 3:** Same-patient classification, HPO, ECGNet ablation, calibration/rejection, 11-detector benchmark, confound controls, and `rr8` DS-1→DS-2 evaluation.
- **Round 4 (Exploratory Context & Per-Record Diagnosis):** Part A error decomposition (`Record 232`, `Record 213`, false-S analysis) and Part B context/neighbour/template evaluation on DS-2, INCART, and SVDB.
- **Revision R1 Frozen Protocol (`E1`–`E9`):**
  - `E1`: DS-1 5-fold record-level CV (selects `C_rr_causal` at `0.5071` before DS-2 evaluation).
  - `E2`: DS-1→DS-2 (10 seeds), INCART, SVDB + Pan–Tompkins detector cross-checks.
  - `E3`: Swapped DS-2→DS-1 evaluation (5 seeds).
  - `E4`: Consistent Pan–Tompkins detector-peaked train/test on MIT-BIH, INCART, SVDB.
  - `E5`: Dataset aggregation (`DS-1 + 37 INCART records` vs. `DS-1` alone).
  - `E6`: Harmonised one-factor preprocessing ablation & shift ladder.
  - `E7`: 10-seed extensions of tuning and DS-1→DS-2 waveform comparisons.
  - `E8`: Record-level bootstrap CIs and paired tests on saved DS-2 predictions.
  - `E9`: Provenance timestamp audit.

## 6. Repository Layout & Results

- `src/` — Data loaders, preprocessing, architectures, uncertainty/shift detectors, evaluation, statistics, visualization.
- `experiments/` — Original, Round 2, Round 3, Round 4, and coverage scripts.
- `revision_r1/` — Frozen-protocol Revision R1 pipeline (`run_r1.py`, etc.).
- `configs/` — `config.yaml`, `PROTOCOL.json`, `selection.json`, `hyperparameters.json`, split definitions, and `environment.json`.
- `tests/` — Synthetic sanity check (`tests/sanity_check.py`) and validation tests.
- `results/` — Verified summary CSV tables (`round1_to_4_tables/` and `revision_r1_tables/`). See [RESULTS_INDEX.csv](RESULTS_INDEX.csv) to map every manuscript table and figure to its source CSV/JSON.
- `ecg_master_notebook.ipynb`, `build_notebook.py`, `run_round4_partA.py`, `run_round4_partB.py`, shell scripts.

## 7. Prediction-File Availability

The release includes the complete set of 750 indexed Revision R1 prediction files and the available Round 4 beat-level prediction outputs. For the E7 random-seed extension experiments, aggregate results, per-run result files and supporting implementation are provided. The additional 50 individual E7 prediction arrays are not included in this release.

Large `.npz` and `.csv.gz` prediction archives (`~1.27 GiB`) are hosted on Figshare (https://doi.org/10.6084/m9.figshare.35364391, pending publication) rather than GitHub. Solely to accommodate network upload limits (`300s` per-part server timeout), the 750 Revision R1 `.npz` files are distributed on Figshare as 52 logical sub-archives (`ecg_predictions_r1_*.zip`, `10.6–29.6 MiB` each); every individual `.npz` array is byte-identical and can be restored and SHA-256 verified using `reconstruct_predictions.py` and `PREDICTION_ARCHIVE_INDEX.csv` (see `PREDICTION_ARCHIVE_RECONSTRUCTION.md`).

## 8. Installation & Reproducibility

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for Python environment setup, synthetic verification (`python tests/sanity_check.py`), inspecting pre-computed results without retraining, and full reproduction commands.

## 9. Known Limitations

- **Record vs. patient level:** MIT-BIH records 201/202 share a patient across DS-1 and DS-2; INCART has 75 records from 32 patients, so record-level intervals are narrower than true patient-level intervals, and `E5` held-out INCART records are not strictly patient-independent.
- **Pipeline causality:** `rr_causal` and `E_ctx_causal` use past beats only, but the default `1.2 × record median RR` beat window uses the full record median unless replaced by a running median in an online system.
- **Context model evidence:** Context improved macro-F1 in `E3` (DS-2→DS-1) and on SVDB, but did **not** improve over `C_rr_causal` in DS-1 CV (`-0.020`, Holm `p = 0.57`) or significantly at the record level on DS-2 (`+0.025`, Holm `p = 1.0`).
- **PTB-XL labels:** PTB-XL lacks beat-level ground-truth labels; predicted beat compositions are model outputs, not verified ground truth.
- **Clinical readiness:** All findings rest on historical public databases with few minority-class patients; **no part of this work is clinically validated or ready for clinical deployment.**

## 10. Citation & Licence

See [CITATION.cff](CITATION.cff) and [LICENSE](LICENSE).
- **Source code:** MIT License (author-owned implementation).
- **Summary tables & documentation:** CC BY 4.0 (author-owned derived outputs), subject to third-party dataset attribution and terms in [DATASET_SOURCES.md](DATASET_SOURCES.md).
