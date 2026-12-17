# Detailed Methodology for Reproducibility

All specifications below match the exact implementation in `ecg_source_code.zip` and the frozen Revision R1 protocol (`revision_r1/PROTOCOL.json` inside `ecg_results_bundle_revision.zip`).

---

## 1. ECG Preprocessing, Filtering, Resampling, and Normalization

| Database | Lead | Native Rate | R-Peak Source | Band-Pass Filter | Resampling | Beat Segmentation Window | Normalization | Per-Record Cap |
|---|---|---:|---|---|---|---|---|---|
| **MIT-BIH (Kaggle split)** | MLII | 360 Hz | Pre-segmented [Kachuee et al., 2018] | As released | 125 Hz (as released) | R-start, 1.2 × median RR, zero-padded to 187 samples | Per-beat min–max `[0, 1]` | None |
| **MIT-BIH raw (DS-1 / DS-2)** | First channel (MLII) | 360 Hz | Reference annotations (`AAMI N, S, V, F`; `Q` excluded) | 4th-order zero-phase Butterworth, 0.5–40 Hz | Polyphase (`scipy.signal.resample_poly`) to 125 Hz | Starting at R peak, length `1.2 × record median RR`, zero-padded/truncated to 187 samples | Per-beat min–max `[0, 1]` | None |
| **INCART** | Lead II | 257 Hz | Reference annotations | Same | Polyphase to 125 Hz | Same | Per-beat min–max `[0, 1]` | 1,500 beats/record (fixed seed 0) |
| **SVDB** | First channel | 128 Hz | Reference annotations | Same | Polyphase to 125 Hz | Same | Per-beat min–max `[0, 1]` | 1,500 beats/record |
| **PTB-XL** | Lead II | 500 Hz | Pan–Tompkins-style detector | Same | Polyphase to 125 Hz | Same | Per-beat min–max `[0, 1]` | 5 beats/record (1,859 records = 9,295 beats) |

- **Leakage-free per-beat normalization:** Each beat `x` is normalized independently via `(x - min(x)) / (max(x) - min(x))` (falling back safely on flatlines). No split-level or record-level amplitude statistics are shared.
- **Signal-quality checks:** Beats with non-finite values or >50% flatline fraction (`max_flatline_fraction: 0.5`) are rejected.
- **P-wave-inclusive window (Revision arms `G_wave_pwave`, `H_rr_causal_pwave`):** Fixed window from `R - 0.5 s` to `R + 1.0 s` (`187` samples at `125 Hz`), incurring a fixed `1.0 s` post-R-peak delay.

---

## 2. R-Peak Detection & Detector Cross-Check (Experiment `E4`)

- Automated QRS detection uses a Pan–Tompkins-style bandpass, derivative, squaring, and moving-window integration detector (`src/preprocessing/signal_ops.py`).
- In Experiment `E4` and detector-peaked evaluations (`ds2_det`, `incart_det`, `svdb_det`), detected peaks are matched to the nearest reference beat annotation within `±150 ms`; unmatched detections are dropped because they lack ground-truth beat labels for scoring.
- Measured detector sensitivity / PPV against annotations (`revision_r1/data_integrity.json`): MIT-BIH `97.0% / 99.6%` (48 records), INCART `96.4% / 99.3%` (75 records), SVDB `99.4% / 99.4%` (78 records).

---

## 3. RR-Interval Features: Causal vs. Non-Causal Definitions

Let `t_i` be the R-peak time of beat `i` in seconds (sampled at 125 Hz), `RR_pre,i = t_i - t_{i-1}`, and `RR_post,i = t_{i+1} - t_i`.

- **Non-causal 8-feature set (`rr8`, original & `B_rr8`):**
  `[RR_pre, RR_post, RR_loc, RR_avg, RR_pre/RR_avg, RR_post/RR_avg, RR_pre/RR_loc, RR_post/RR_pre]`
  where `RR_loc` is the mean of the 10 preceding RR intervals and `RR_avg` is the median RR interval across the **entire recording**. Requires future beat `t_{i+1}` (one RR interval delay, ~0.8 s at 75 bpm) and full-record offline access.
- **Causal 6-feature set (`rr_causal`, `C_rr_causal`):**
  `[RR_pre, RR_loc, RR_base, RR_pre/RR_base, RR_pre/RR_loc, RR_loc/RR_base]`
  where `RR_base` is the causal running median of up to the **300 preceding** RR intervals (`0.8 s` placeholder for the first beat of a record). Uses past beats only (`0` added RR-feature latency).
- **Clipping & standardization:** Intervals clipped to `[0, 3]` s and ratios to `[0, 5]`, then z-scored using **DS-1 training-split** means and standard deviations only.
- **Shuffled null control (`ResNet1D+RR-null-DS12`, `F_rr_causal_shuffled`):** Identical RR feature marginal distribution permuted across beats to break beat-to-timing alignment.

> **Important caveat on pipeline causality:** Although `rr_causal` and `E_ctx_causal` use only past beats, the default beat segmentation window (`1.2 × record median RR`) still uses the whole record's median RR; a fully online pipeline would substitute a running median such as `RR_base`.

---

## 4. Context Window Construction (`Round 4` vs. `Revision R1`)

- **Round 4 exploratory context (`ResNet1D+RR+ctx-DS12`, 4 channels, non-causal):** `[x_{i-1}, x_i, x_{i+1}, x̄_i]` + `rr8`, where `x̄_i` is the element-wise median of up to 50 **preceding** beats in the same record. Missing boundary beats are zero-filled (`round4_ctx_fallbacks.json`). Ablations: `nbr` = `[x_{i-1}, x_i, x_{i+1}]` (3 channels), `tmpl` = `[x_i, x̄_i]` (2 channels). Designed after Round 4 Part A per-record DS-2 error analysis (Record 232 S-beat and Records 202/219 false-S observations).
- **Revision R1 full context (`D_ctx_full_rr8`, non-causal):** `[x_{i-1}, x_i, x_{i+1}, x̄_i]` + `rr8` (re-implemented under the frozen protocol).
- **Revision R1 causal context (`E_ctx_causal`, causal context + causal RR):** `[x_{i-2}, x_{i-1}, x_i, x̄_i]` + `rr_causal`. Uses no future beats.

---

## 5. Model Architectures and Training Configuration

- **Classical baselines (`src/models/svm_baseline.py`, `src/models/classical.py`):** 27 handcrafted morphology, duration, DWT wavelet, and spectral features with validation-tuned Linear SVM (sigmoid calibrated), Logistic Regression, Decision Tree, Random Forest, and MLP.
- **Deep waveform architectures (`src/models/architectures.py`):**
  - `PlainCNN1D` (36,133 params): 3 Conv1d blocks (32, 64, 128 channels; kernels 7, 5, 3) + GlobalAvgPool + Dropout(`p=0.3`) + Linear.
  - `ResNet1D` (177,381 params): Conv1d stem (`k=7`, 32 ch) + 3 residual blocks (32, 64, 128 ch) + GlobalAvgPool + Dropout + Linear.
  - `BiLSTM` (150,949 params): 2-layer bidirectional LSTM (hidden width 64) over non-overlapping 4-sample patches packed to true unpadded beat length.
  - `ECGNet` (40,470 params): `PlainCNN1D` + distributed dropout (`p=0.3`) after every conv block + 4-head temporal self-attention.
  - **Published baselines:** Layer-by-layer re-implementations of `Kachuee2018` and `Acharya2017` (plus `Kachuee2018-published-protocol`).
  - **SNGP (`src/models/sngp.py`):** Spectral-normalized `ResNet1D` with random-Fourier-feature Gaussian process output layer and training Laplace covariance.
  - **RR & context models:** RR vector embedded via `Linear(n_rr, 32)-ReLU-Linear(32, 32)-ReLU` and concatenated with pooled waveform features; context channels alter only the input channel count `C` of the first `Conv1d`.
- **Optimization:** AdamW (`lr=1e-3`, `weight_decay=1e-4`, cosine schedule, gradient clip `5.0`, mixed precision, max 40 epochs, early stopping patience `8` on validation macro-F1). Revision R1 arms share the DS-1-validation-tuned ResNet hyperparameters (`configs/hyperparameters.json`: `lr=1e-3`, `weight_decay=1e-4`, `batch_size=128`, `dropout=0.3`, `class_weight_power=0.5`).

---

## 6. Uncertainty & Feature-Space Detectors (`src/uncertainty/`)

- **Softmax outputs:** Maximum softmax probability (`1 - max p`), softmax entropy, and negative energy score.
- **MC Dropout:** `T = 20` stochastic forward passes (dropout active, BatchNorm in eval mode); predictive entropy and mutual information (BALD).
- **Deep Ensembles & Last-Layer Laplace:** Multi-seed ensemble entropy/MI; last-layer Laplace fits GGN Hessian + prior precision `τ` tuned on validation NLL and estimates predictive entropy via **100 Monte Carlo weight samples** from the posterior `N(Ŵ, P^{-1})`.
- **Feature-space scores (fitted on training features of the model being scored):**
  - **Mahalanobis:** Class means + pooled within-class covariance `S` with diagonal shrinkage `10^{-3} · trace(S) / d`; score = minimum Mahalanobis distance across classes.
  - **kNN:** L2-normalized penultimate features, `k = 50`, up to `50,000` training features (fixed seed `0`); score = Euclidean distance to `k`-th nearest neighbor.
  - **GDA density:** Full class-conditional Gaussians `N(μ_c, Σ_c)` with diagonal jitter `10^{-4}` (increased ×10 until positive definite) and training class priors; score = `-log mixture density`.

---

## 7. Model Selection & Statistical Procedures

- **Original / Round 4 DS-1/DS-2 rule:** Highest mean DS-1 validation macro-F1 across 5 validation records (`114, 115, 122, 201, 207`) -> selected `Kachuee2018+RR-DS12` (`0.5378`).
- **Revision R1 pre-registered rule (`selection.json`):** Highest pooled out-of-fold macro-F1 in DS-1 5-fold patient-level CV (`E1`, 22 DS-1 records, never touching DS-2) -> selected `C_rr_causal` (`0.5071`).
- **Record-level (patient-level) bootstrap:** Two-level cluster bootstrap resampling test records with replacement (`2,000` resamples for classification metrics/differences; `1,000` for detection AUROC), recomputing metrics per seed and averaging across seeds (`95%` percentile CIs, two-sided paired bootstrap p-values, Holm–Bonferroni correction within each protocol family). Seed-paired `t` / exact Wilcoxon signed-rank tests (selected by Shapiro–Wilk) are reported separately for training-seed variance.
