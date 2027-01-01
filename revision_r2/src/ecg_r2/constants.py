"""Fixed facts and pre-specified design choices of Revision R2.

Everything here was fixed before any corrected result was computed. Changing a value changes
the frozen protocol hash (protocol.py), and the runner then refuses to continue in the same
output root.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# --------------------------------------------------------------------------- #
# MIT-BIH Arrhythmia Database
# --------------------------------------------------------------------------- #
# de Chazal et al. (2004) inter-patient division; paced records 102, 104, 107, 217 excluded.
DS1: List[str] = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
                  "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
DS2: List[str] = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
                  "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]
PACED = ["102", "104", "107", "217"]
# DS-1 validation records of the manuscript (Section 3.3) and of R1.
VAL5: List[str] = ["114", "115", "122", "201", "207"]
# PhysioNet MIT-BIH directory: "Records 201 and 202 came from the same male subject."
# Every other record is a different subject. No other identity is inferred.
MITBIH_SAME_SUBJECT: Dict[str, str] = {"201": "mitdb_p201_202", "202": "mitdb_p201_202"}
STRICT_EXCLUDED_RECORDS: List[str] = ["201", "202"]

# --------------------------------------------------------------------------- #
# St Petersburg INCART 12-lead Arrhythmia Database
# --------------------------------------------------------------------------- #
# Official mapping, https://physionet.org/content/incartdb/1.0.0/files-patients-diagnoses.txt
# (retrieved 2026-12-30). Used ONLY as a cross-check of the patient numbers that each WFDB
# header states in a comment line "patient N"; a disagreement is a hard error.
INCART_OFFICIAL_PATIENT_RECORDS: Dict[int, List[int]] = {
    1: [1, 2], 2: [3, 4, 5], 3: [6, 7], 4: [8], 5: [9, 10, 11], 6: [12, 13, 14], 7: [15],
    8: [16, 17], 9: [18, 19], 10: [20, 21, 22], 11: [23, 24], 12: [25, 26], 13: [27, 28],
    14: [29, 30, 31, 32], 15: [33, 34], 16: [35, 36, 37], 17: [38, 39], 18: [40, 41],
    19: [42, 43], 20: [44, 45, 46], 21: [47, 48], 22: [49, 50], 23: [51, 52, 53],
    24: [54, 55, 56], 25: [57, 58], 26: [59, 60, 61], 27: [62, 63, 64], 28: [65, 66, 67],
    29: [68, 69], 30: [70, 71], 31: [72, 73], 32: [74, 75]}
INCART_OFFICIAL_SOURCE = ("https://physionet.org/content/incartdb/1.0.0/"
                          "files-patients-diagnoses.txt")
INCART_N_RECORDS, INCART_N_PATIENTS = 75, 32

# Pre-specified patient-disjoint partition (given in the R2 request, generated before any
# corrected test result was examined). Frozen in r2_frozen_protocol.json.
INCART_PARTITION: Dict[str, List[int]] = {
    "train": [1, 2, 3, 5, 6, 7, 10, 12, 16, 19, 23, 24, 26, 29, 30, 32],
    "val": [4, 9, 27],
    "test": [8, 11, 13, 14, 15, 17, 18, 20, 21, 22, 25, 28, 31],
}
INCART_EXPECTED_RECORD_COUNTS = {"train": 39, "val": 6, "test": 30}

# --------------------------------------------------------------------------- #
# classes
# --------------------------------------------------------------------------- #
CLASS_NAMES = ("N", "S", "V", "F")      # index order used in every probability matrix
N_CLASSES = 4                            # Q (index 4) is dropped for the 4-class task

# --------------------------------------------------------------------------- #
# model arms (identical to revision_r1.run_r1.ARMS; tests/test_r1_compat.py checks this)
# --------------------------------------------------------------------------- #
# name -> (feature_set, pipeline overrides)
ARMS: Dict[str, Tuple[str, Dict[str, str]]] = {
    "A_wave": ("wave", {}),
    "B_rr8": ("rr8", {}),
    "C_rr_causal": ("rr_causal", {}),
    "D_ctx_full_rr8": ("ctx_full", {}),
    "E_ctx_causal": ("ctx_causal", {}),
    "F_rr_causal_shuffled": ("rr_causal_shuffled", {}),
    "G_wave_pwave": ("wave", {"window": "centered"}),
    "H_rr_causal_pwave": ("rr_causal", {"window": "centered"}),
}
PRIORITY_ARMS = ["A_wave", "B_rr8", "C_rr_causal", "D_ctx_full_rr8", "E_ctx_causal"]
EXTRA_ARMS = ["F_rr_causal_shuffled", "G_wave_pwave", "H_rr_causal_pwave"]

# R2-E7: the five RR/context comparisons (a minus b). One Holm family per evaluation set
# and protocol.
E7_COMPARISONS: List[Tuple[str, str, str]] = [
    ("C_rr_causal", "A_wave", "causal RR vs waveform"),
    ("B_rr8", "C_rr_causal", "non-causal RR vs causal RR"),
    ("E_ctx_causal", "C_rr_causal", "causal context vs causal RR"),
    ("D_ctx_full_rr8", "B_rr8", "full context vs non-causal RR"),
    ("D_ctx_full_rr8", "E_ctx_causal", "full context vs causal context"),
]
# Comparisons of the extra arms (extended mode), a separate Holm family.
EXTRA_COMPARISONS: List[Tuple[str, str, str]] = [
    ("C_rr_causal", "F_rr_causal_shuffled", "RR timing vs shuffled RR"),
    ("G_wave_pwave", "A_wave", "P-wave window vs R-start window"),
    ("H_rr_causal_pwave", "C_rr_causal", "P-wave window + causal RR vs causal RR"),
]

# --------------------------------------------------------------------------- #
# extraction and evaluation constants carried over from R1 (unchanged)
# --------------------------------------------------------------------------- #
EXT_CAP = 1500                 # beats per external record (manuscript and R1)
PEAK_TOLERANCE_S = 0.150       # R1 detector-to-annotation tolerance, kept unchanged
SUBSAMPLE_SEED = 0             # per-record subsample seed of R1 (load_annotated re-seeds)

# R1 preprocessing variants of the shift ladder (revision_r1.run_r1.e6_preprocessing)
PREPROCESSING_VARIANTS: List[Tuple[str, Dict[str, str]]] = [
    ("filter: none", {"filt": "none"}),
    ("filter: 1-30 Hz", {"filt": "bp1-30"}),
    ("resampling: linear", {"resample": "linear"}),
    ("normalisation: z-score", {"norm": "zscore"}),
    ("window: fixed 1.2 s", {"winrule": "fixed"}),
    ("R peaks: Pan-Tompkins", {"peaks": "detector"}),
]

# Detectors evaluated for shift and patient detection. Higher score = more shifted.
DETECTORS = ["msp", "softmax_entropy", "energy", "mc_entropy", "mc_mutual_info",
             "mahalanobis", "knn", "gda_density"]

# --------------------------------------------------------------------------- #
# R2-E3 nested cross-validation: search space fixed in advance, independent of DS-2
# --------------------------------------------------------------------------- #
NESTED_SEARCH_SPACE: List[Dict[str, float]] = [
    {"learning_rate": lr, "dropout": dr, "class_weight_power": cwp}
    for lr in (1e-3, 3e-4) for dr in (0.3, 0.5) for cwp in (0.5, 1.0)]
NESTED_OUTER_FOLDS, NESTED_INNER_FOLDS = 5, 3

# --------------------------------------------------------------------------- #
# R2-E4 familiar-versus-unseen design
# --------------------------------------------------------------------------- #
E4_TRAIN_FRACTION = 0.60       # first 60 % of each familiar record trains the model
E4_GUARD_S = 30.0              # guard interval removed between the two segments
E4_EVAL_FRACTION = 0.30        # last 30 % of every record is the evaluation segment
E4_SPLIT_B_SEED = 2027         # sensitivity split: pre-specified seed
