"""REVIEW_EVIDENCE.md (reviewer comment -> evidence -> status) and the reproducibility
export (Reviewer 1, comment 7).

A comment is DONE only when every section it depends on finished COMPLETE and its
result files exist. Comments that only the manuscript text can answer are WRITING and
are never marked done here.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import pandas as pd

ITEMS = [
    ("R1.1", "Test-set adaptation of the context model",
     ["P", "E1", "E3", "E9"], ["selection.json", "tables/r1_E1_cv_cvtest_summary.csv",
                               "tables/r1_E3_swap_ds1_summary.csv", "provenance_ds2_vs_context.json"],
     "Pre-registered protocol; DS-1 patient-level CV (selection never touches DS-2); swapped "
     "DS-2->DS-1; held-out INCART (E5); provenance timestamps"),
    ("R1.2", "Preprocessing effects isolated", ["E6", "E4"],
     ["tables/r1_E6_preprocessing_and_ladder_summary.csv"],
     "one-factor ablation of filter, resampling, normalisation, window, R-peak source on the "
     "same DS-2 patients; harmonised external comparison"),
    ("R1.3", "Causal vs non-causal features, real-time use", ["E1", "E2"],
     ["tables/r1_E2_ds12_ds2_summary.csv", "tables/r1_E2_ds12_ds2_paired.csv"],
     "causal RR and causal context arms vs the non-causal ones; latency per feature set"),
    ("R1.4", "Consistent R-peak detection", ["D", "E4", "E2"],
     ["data_integrity.json", "tables/r1_E4_detector_peaks_ds2_summary.csv",
      "tables/r1_E2_ds12_ds2_det_summary.csv"],
     "Pan-Tompkins agreement with annotations per database; models trained and tested with "
     "detector peaks on every database; annotation-trained models on detector-peaked beats"),
    ("R1.5", "Patient-level CIs; five-seed comparisons", ["E8", "E7", "E2"],
     ["tables/r1_E8_manuscript_ds2_record_bootstrap.csv", "tables/r1_E7_ds12_paired_10seeds.csv",
      "tables/r1_E7_intra_paired_10seeds.csv"],
     "record-level two-level bootstrap for every DS-2 result; five-seed arms extended to ten"),
    ("R1.6", "PTB-XL predicted-label composition", [], [],
     "WRITING: state that PTB-XL composition is model-predicted, not verified; keep the "
     "NORM-only (record-level) contrast as the only label-based check"),
    ("R1.7", "Reproducibility, public code and predictions", ["R"],
     ["release/METHODS_DETAILS.md", "release/code_snapshot.zip", "release/environment.json"],
     "code snapshot with checksum, configurations, hyper-parameters, methods details, beat-level "
     "predictions; public repository/DOI is an author action"),
    ("R1.8", "What feature-space detectors detect", ["E6"],
     ["tables/r1_E6_preprocessing_and_ladder_summary.csv"],
     "shift ladder: preprocessing-only vs patient-only vs database shift, same reference"),
    ("R1.9", "Limitations reflected in conclusions", ["E1"], ["tables/r1_E1_cv_cvtest_summary.csv"],
     "WRITING, supported by CV results that do not depend on 5 validation records"),
    ("R1.m1", "Terminology; beat/record/patient levels", [], [], "WRITING"),
    ("R1.m2", "No P wave in the beat window", ["E1", "E2"],
     ["tables/r1_E2_ds12_ds2_summary.csv"], "P-wave-inclusive window arms G and H"),
    ("R1.m3", "DOI / metadata placeholders", [], [], "WRITING (editorial)"),
    ("R2.1", "Why these three confounders", ["E6"],
     ["tables/r1_E6_preprocessing_and_ladder_summary.csv"],
     "WRITING, supported by the ladder magnitudes"),
    ("R2.2", "Abstract clarity", [], [], "WRITING"),
    ("R2.3", "Organisation (define S beats first etc.)", [], [], "WRITING"),
    ("R2.4", "Compare with Labdi et al. (2022)", ["E5"],
     ["tables/r1_E5_agg_ds2_summary.csv", "tables/r1_E5_ds1only_incart_heldout_summary.csv"],
     "dataset-aggregation experiment (DS-1 + INCART) + WRITING"),
    ("R2.5", "English, figures, discussion", [], [], "WRITING"),
]


def _status(R1: Path):
    try:
        return json.loads((R1 / "status.json").read_text())
    except Exception:  # noqa: BLE001
        return {}


def write_evidence(R1: Path, OLD_ROOT: Path) -> str:
    st = _status(R1)
    lines = [f"# Reviewer evidence - revision round 1 ({time.strftime('%Y-%m-%d %H:%M')})", "",
             "DONE = the sections finished COMPLETE and the files exist. It does not judge "
             "whether a result supports the paper. WRITING = answered in the manuscript text.", "",
             "| Comment | Concern | Status | Evidence | How |", "|---|---|---|---|---|"]
    for cid, concern, secs, files, how in ITEMS:
        if not secs:
            s = "WRITING"
        else:
            ss = [st.get(x, {}).get("status") for x in secs]
            have = all((R1 / f).exists() for f in files)
            if "FAILED" in ss:
                s = "FAILED"
            elif all(x == "COMPLETE" for x in ss) and have:
                s = "DONE" + (" + WRITING" if how.startswith("WRITING") else "")
            elif any(x in ("COMPLETE", "PARTIAL", "RUNNING") for x in ss) or have:
                s = "PARTIAL"
            else:
                s = "NOT RUN"
        lines.append(f"| {cid} | {concern} | **{s}** | {', '.join(files) or '-'} | {how} |")
    lines += ["", "## Section status", ""]
    for k, v in st.items():
        lines.append(f"- {k}: {v.get('status')} {v.get('detail', '')} ({v.get('minutes', '?')} min)")
    for name in ("selection.json", "data_integrity.json", "provenance_ds2_vs_context.json"):
        f = R1 / name
        if f.exists():
            lines += ["", f"## {name}", "```", f.read_text()[:4000], "```"]
    for f in sorted((R1 / "tables").glob("*summary.csv")) + sorted((R1 / "tables").glob("*paired*.csv")):
        try:
            df = pd.read_csv(f)
        except Exception:  # noqa: BLE001
            continue
        keep = [c for c in df.columns if not c.endswith(("_ci_low", "_ci_high")) or c.startswith("macro_f1")]
        lines += ["", f"### {f.name}", "```", df[keep].round(4).to_string(index=False, max_rows=60), "```"]
    text = "\n".join(lines)
    (R1 / "REVIEW_EVIDENCE.md").write_text(text)
    return text


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_release(PROJECT: Path, OLD_ROOT: Path, R1: Path) -> None:
    rel = R1 / "release"
    (rel / "configs").mkdir(parents=True, exist_ok=True)
    # 1. code snapshot
    code = rel / "code_snapshot.zip"
    with zipfile.ZipFile(code, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("src", "experiments", "revision_r1", "configs", "tests", "app"):
            for p in (PROJECT / sub).rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(PROJECT))
        for p in PROJECT.glob("*"):
            if p.is_file() and p.suffix in (".py", ".sh", ".md", ".ipynb", ".txt", ".yaml") \
                    or p.name in ("PROJECT_VERSION", "requirements.txt"):
                z.write(p, p.name)
    # 2. configurations and choices
    for f in [PROJECT / "configs" / "config.yaml", R1 / "PROTOCOL.json", R1 / "selection.json",
              R1 / "hyperparameters.json", R1 / "swap_split.json", R1 / "aggregation_split.json"] + \
             sorted((OLD_ROOT / "results" / "logs").glob("hpo_*_best.json")) + \
             sorted((OLD_ROOT / "results" / "logs").glob("*scaler*.json")) + \
             [OLD_ROOT / "results" / "logs" / "ds12_summary.json"]:
        if f.exists():
            shutil.copy2(f, rel / "configs" / f.name)
    # 3. environment
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        env.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:  # noqa: BLE001
        pass
    try:
        env["pip_freeze"] = subprocess.run(["python", "-m", "pip", "freeze"], capture_output=True,
                                           text=True, timeout=120).stdout.splitlines()
    except Exception:  # noqa: BLE001
        pass
    (rel / "environment.json").write_text(json.dumps(env, indent=2))
    # 4. methods details
    (rel / "METHODS_DETAILS.md").write_text(METHODS_DETAILS)
    # 5. checksums
    sums = {p.name: _sha256(p) for p in rel.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"}
    (rel / "SHA256SUMS.txt").write_text("\n".join(f"{v}  {k}" for k, v in sorted(sums.items())))


METHODS_DETAILS = """# Methods details for reproduction (Reviewer 1, comment 7)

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
"""
