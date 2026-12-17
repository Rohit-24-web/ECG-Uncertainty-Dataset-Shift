# Methods details for reproduction (Reviewer 1, comment 7)

All values below are those used by the code in code_snapshot.zip; configs/ holds the
exact configuration and every selected hyper-parameter.

## Beat extraction, per database
| Database | Lead | Native fs | R peaks | Filter | Resampling | Window | Normalisation | Cap |
|---|---|---|---|---|---|---|---|---|
| MIT-BIH (Kaggle split) | MLII | 360 Hz | as released by Kachuee et al. | as released | to 125 Hz (as released) | R-start, 1.2 x median RR | per-beat min-max | - |
| MIT-BIH raw (DS-1/DS-2) | MLII (first channel) | 360 Hz | reference annotations | 4th-order zero-phase Butterworth 0.5-40 Hz | polyphase to 125 Hz | R-start, 1.2 x record median RR, zero-padded to 187 | per-beat min-max | none |
| INCART | II | 257 Hz | reference annotations | same | polyphase | same | same | 1500 beats/record (fixed random subsample, seed 0) |
| SVDB | ECG1 | 128 Hz | reference annotations | same | polyphase | same | same | 1500 beats/record |
| PTB-XL | II | 500 Hz | Pan-Tompkins-style detector | same | polyphase | same | same | beats per record as in config |
Revision experiment E4 re-runs MIT-BIH, INCART and SVDB with the same Pan-Tompkins
detector as PTB-XL; a detected peak takes the label of the nearest annotation within 150 ms
and unmatched detections are dropped (detector sensitivity/PPV in data_integrity.json).

## RR features
Positions t_i of all labelled beats of a record (125 Hz), RR_pre = t_i - t_{i-1},
RR_post = t_{i+1} - t_i.
* rr8 (manuscript, NON-CAUSAL): RR_pre, RR_post, RR_loc = mean of the previous 10 RR,
  RR_avg = median RR of the whole record, RR_pre/RR_avg, RR_post/RR_avg, RR_pre/RR_loc,
  RR_post/RR_pre. Needs the next beat and the whole record (offline analysis only).
* rr_causal (revision, CAUSAL): RR_pre, RR_loc (previous 10), RR_base = median of the
  previous 300 RR, RR_pre/RR_base, RR_pre/RR_loc, RR_loc/RR_base. Only past beats; no added
  delay. First beat of a record: 0.8 s placeholders.
Seconds clipped to [0, 3], ratios to [0, 5]; z-scored with DS-1-training statistics only.

## Context
* full context (manuscript, NON-CAUSAL): channels [x_{i-1}, x_i, x_{i+1}, template_i];
  one RR interval of latency (~0.8 s at 75 bpm) plus the whole-record RR median of rr8.
* causal context (revision): [x_{i-2}, x_{i-1}, x_i, template_i] with rr_causal; no delay.
* template_i = element-wise median of up to 50 PRECEDING beats of the same record (causal).
Neighbours are the adjacent usable beats of the record; a missing neighbour is a zero channel.

## Models and training
ResNet1D: stem Conv1d(k, 32, 7) + BN + ReLU, residual blocks 32-64-128, global average
pooling; RR branch Linear(n_rr, 32)-ReLU-Linear(32, 32)-ReLU concatenated before dropout and
the linear classifier. AdamW, cosine schedule, mixed precision, gradient clipping 5, early
stopping on validation macro-F1 (patience in configs/config.yaml), best checkpoint restored.
Hyper-parameters: configs/hyperparameters.json (the DS-1-validation choice for ResNet1D).
Headline predictions: single softmax pass. Uncertainty: 20 MC-dropout passes.

## Shift scores (src/uncertainty/shift_detectors.py)
* Mahalanobis: class means + one SHARED covariance of the training features, shrinkage
  1e-3 x trace/d added to the diagonal; score = minimum Mahalanobis distance to a class mean.
* kNN: L2-normalised penultimate features, k = 50, at most 50,000 training features
  (random subsample, seed 0); score = distance to the k-th neighbour.
* GDA density: one full-covariance Gaussian per class (jitter 1e-4, increased x10 until
  positive definite), class priors from training frequencies; score = -log mixture density.
* Last-layer Laplace: full-covariance GGN Hessian of the final layer plus prior precision
  tau chosen on validation NLL; predictive = Monte Carlo average over 100 sampled
  last-layer weights. (The submitted manuscript says "probit approximation"; the code uses
  Monte Carlo sampling - the text should be corrected.)
* SNGP: spectral normalisation of the ResNet weights, random-Fourier-feature GP output,
  Laplace covariance fitted on the training set at the selected checkpoint.
Feature-space detectors are fitted on the training beats of the model being scored.

## Statistics
Statistical unit: the record (patient). Two-level bootstrap: resample test records with
replacement (2000 resamples), recompute the metric for every seed, average over seeds;
95 % percentile interval. Paired version resamples the same records for both models; two-
sided bootstrap p-value; Holm correction within each protocol. Seed-paired t / Wilcoxon
tests are reported alongside. Detection AUROC: record-level cluster bootstrap (1000).
