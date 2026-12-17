"""Generates ecg_master_notebook.ipynb - the top-to-bottom Kaggle notebook."""
from __future__ import annotations

import json
from pathlib import Path

CELLS = []


def md(text: str) -> None:
    CELLS.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})


# --------------------------------------------------------------------------- #
md("""
# Uncertainty-Aware Arrhythmia Classification Under Cross-Dataset ECG Distribution Shift

**Research question.** Can an ECG arrhythmia classifier recognise when its predictions
become unreliable under cross-dataset distribution shift, and does uncertainty-aware
rejection improve the reliability of the predictions it does accept?

**Before you run anything, three things this notebook will *not* do:**

1. It will not assign beat-level labels to PTB-XL. PTB-XL diagnoses are record-level;
   broadcasting them to individual beats manufactures false ground truth. PTB-XL is used
   as an *unlabeled external domain*, plus one restricted NORM-only sensitivity probe.
2. It will not claim patient-independent evaluation. The Kaggle MIT-BIH mirror has no
   patient identifiers, so the split is intra-patient and reported as such.
3. It will not report a number it did not compute. Missing results appear as `n/a`.

**Where it runs.** On Kaggle, or on any Linux machine with a GPU (for example a
college server reached over SSH). Off Kaggle, paths come from environment variables -
`ECG_PROJECT_DIR`, `ECG_DATA_ROOT`, `ECG_OUTPUT_ROOT`, `ECG_PREVIOUS_RESULTS` - which
`run_pipeline.sh` sets; see `RUN_ON_SERVER.md`.

**Runtime.** Sections 1-18 run in roughly 1-2 h on a free T4. The 10-seed sweep
(section 19) adds several hours; it is resumable, so an interrupted session picks up
where it stopped.
""")

md("## 1. Environment setup")
code("""
!pip install -q wfdb PyWavelets 2>/dev/null
import sys, subprocess
print("wfdb:", subprocess.run([sys.executable, "-c", "import wfdb; print(wfdb.__version__)"],
                              capture_output=True, text=True).stdout.strip())
""")

code("""
# Works in two places:
#  * Kaggle - the source is found under /kaggle/input and copied somewhere writable.
#  * Any other machine (college server over SSH, laptop) - the source is used in place,
#    and every path comes from an environment variable with a sensible default.
import os, sys, shutil
from pathlib import Path

def _version(root):
    try:
        return tuple(int(x) for x in (Path(root) / "PROJECT_VERSION").read_text().strip().split("."))
    except Exception:
        return (0,)

ON_KAGGLE = Path("/kaggle/input").is_dir() and not os.environ.get("ECG_PROJECT_DIR")

if ON_KAGGLE:
    def _find_project_root():
        hits = []
        for depth in range(1, 6):          # depth-limited: PTB-XL has ~40k files
            for src in Path("/kaggle/input").glob("/".join(["*"] * depth + ["src"])):
                root = src.parent
                if src.is_dir() and (root / "configs").is_dir() and (root / "experiments").is_dir():
                    hits.append(root)
        hits.sort(key=lambda p: (_version(p), -len(p.parts)), reverse=True)
        for h in hits:
            print(f"  candidate {'.'.join(map(str, _version(h))):>14}  {h}")
        return hits[0] if hits else None

    SRC_ROOT = _find_project_root()
    if SRC_ROOT is None:
        raise FileNotFoundError("Project source not found under /kaggle/input "
                                "(no folder with src/, configs/ and experiments/).")
    PROJECT_DIR = Path("/kaggle/working/ecg_project")      # /kaggle/input is read-only
    if PROJECT_DIR.exists():
        shutil.rmtree(PROJECT_DIR)
    shutil.copytree(SRC_ROOT, PROJECT_DIR,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"))
    DATA_ROOT = Path("/kaggle/input")
    OUTPUT_ROOT = Path("/kaggle/working/ecg_project_out")
    PREVIOUS_RESULTS_DIR = Path("/kaggle/input")
    WORK_ROOT = Path("/kaggle/working")
else:
    def _here():
        for c in [os.environ.get("ECG_PROJECT_DIR"), Path.cwd(), *Path.cwd().parents]:
            if c and (Path(c) / "src").is_dir() and (Path(c) / "experiments").is_dir():
                return Path(c).resolve()
        raise FileNotFoundError("Set ECG_PROJECT_DIR to the folder holding src/, configs/ "
                                "and experiments/ (the unzipped project).")
    PROJECT_DIR = _here()
    # e.g. ~/ECG_Project/project_source/ecg_project_revision -> ~/ECG_Project
    _base = next((q for q in PROJECT_DIR.parents if (q / "data").is_dir()), PROJECT_DIR.parent)
    DATA_ROOT = Path(os.environ.get("ECG_DATA_ROOT", _base / "data")).expanduser()
    OUTPUT_ROOT = Path(os.environ.get("ECG_OUTPUT_ROOT", _base / "outputs")).expanduser()
    PREVIOUS_RESULTS_DIR = Path(os.environ.get("ECG_PREVIOUS_RESULTS",
                                               _base / "previous_results")).expanduser()
    WORK_ROOT = OUTPUT_ROOT
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"ECG_DATA_ROOT={DATA_ROOT} does not exist. It must contain "
                                "mitbih_train.csv / mitbih_test.csv and the PTB-XL folder.")

os.environ["ECG_DATA_ROOT"] = str(DATA_ROOT)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
print("running on      :", "Kaggle" if ON_KAGGLE else "local / server")
print("project         :", PROJECT_DIR, "| version", ".".join(map(str, _version(PROJECT_DIR))))
print("data root       :", DATA_ROOT)
print("output root     :", OUTPUT_ROOT)
print("previous results:", PREVIOUS_RESULTS_DIR)
""")

md("## 2. Package verification and environment report")
code("""
from src.utils import environment_report, get_device, load_config, set_seed, ResultsIO
env = environment_report()
device = get_device()
""")

md("## 3. Configuration")
code("""
cfg = load_config(PROJECT_DIR / "configs" / "config.yaml")
cfg.paths.output_root = str(OUTPUT_ROOT)

# FULL_RUN = True gives the paper numbers (10 seeds, full epochs). ECG_FULL_RUN=0 gives a
# short smoke run.
FULL_RUN = os.environ.get("ECG_FULL_RUN", "1") != "0"
if not FULL_RUN:
    cfg.training.epochs = 8
    cfg.experiment.seeds = [0, 1, 2]
    cfg.uncertainty.mc_samples = 20
    cfg.data.ptbxl_ood_max_records = 400

io = ResultsIO(cfg.paths.output_root)
set_seed(cfg.experiment.seeds[0], cfg.experiment.deterministic)
print("output root:", io.root)
print("seeds:", list(cfg.experiment.seeds), "| epochs:", cfg.training.epochs)
""")

md("""
## 3b. Resume from a previous session (Kaggle stops a session after 12 h)

Training is resumable: every finished run leaves a `*_result.json` and a checkpoint, and a
finished run is skipped on re-run. This cell brings the previous session's output back so
it can be skipped.

**How:** save/commit the notebook, open the session that was cut off (or the last
completed one), then **Add Input -> Notebook Output Files** and pick it. Re-run.
Only files that make a run reusable are restored (result record + checkpoint); figures and
CSVs are never treated as trained models. `TIME_BUDGET_HOURS` stops new runs from starting
so the session ends cleanly before the GPU quota or the 12 h limit runs out.
""")
code("""
import time
# Hours this session may spend STARTING new training runs. Kaggle's hard limit is 12 h;
# with a limited weekly GPU quota set it to (hours of quota left - 0.5).
# Off Kaggle there is no 12 h limit, so the defaults are generous. Override with the
# ECG_TRAIN_HOURS / ECG_PART2_HOURS environment variables.
TIME_BUDGET_HOURS = float(os.environ.get("ECG_TRAIN_HOURS", 3.5 if ON_KAGGLE else 48))
PART2_BUDGET_HOURS = float(os.environ.get("ECG_PART2_HOURS", 3.0 if ON_KAGGLE else 48))
DEADLINE = time.time() + TIME_BUDGET_HOURS * 3600

from src.restore import restore_runs
# Copies finished runs from an earlier session's output (e.g. a Kaggle ecg_project_out
# folder) into OUTPUT_ROOT. Runs already in OUTPUT_ROOT are kept as they are.
if PREVIOUS_RESULTS_DIR.is_dir():
    restore_report = restore_runs(cfg.paths.output_root, search_root=PREVIOUS_RESULTS_DIR)
else:
    restore_report = {"note": f"{PREVIOUS_RESULTS_DIR} does not exist - nothing to restore"}
    print(restore_report["note"])
io.save_json(restore_report, "logs", "restore_report.json")
print()
print(f"this session will stop starting new runs after {TIME_BUDGET_HOURS} h")
""")

md("""
### 3c. What is left to train

Counts runs that are complete *and* have their checkpoint. Everything counted as done
here is skipped below; everything else trains (partial runs resume from their epoch).
""")
code("""
from experiments.run_experiment import ABLATION_VARIANTS
from src.utils import make_experiment_id
_seeds = list(cfg.experiment.seeds)
_main = [make_experiment_id(m, s_, "") for m in ["ECGNet", "PlainCNN1D", "BiLSTM", "ResNet1D"]
         for s_ in _seeds]
_abl = [make_experiment_id("ECGNet", s_, v) for v in ABLATION_VARIANTS for s_ in _seeds]
_svm = [make_experiment_id("SVM", s_, "baseline") for s_ in _seeds[:3]]
for name, ids, ck in [("main multi-seed", _main, True), ("ablation", _abl, True),
                      ("SVM", _svm, False)]:
    left = [i for i in ids if not io.has_result(i, require_checkpoint=ck)]
    resumable = [i for i in left if io.checkpoint_path(i).exists()]
    print(f"{name:<16} done {len(ids)-len(left):>3}/{len(ids):<3}  left {len(left):>3}"
          f"  (of which resumable mid-training: {len(resumable)})")
""")

md("""
## 4-5. Dataset discovery and verification

Nothing below hard-codes a filename. `run_discovery` walks `DATA_ROOT` (`/kaggle/input` on Kaggle), reports what
is actually present, and raises a specific error if PTB-XL waveforms are missing.
""")
code("""
from src.data.discovery import run_discovery
try:
    discovery = run_discovery(cfg, input_root=DATA_ROOT, require_ptbxl=True)
    PTBXL_OK = discovery["ptbxl_available"]
except Exception as e:
    print(f"\\nPTB-XL unavailable -> the OOD arm will be skipped.\\n{e}")
    discovery = run_discovery(cfg, input_root=DATA_ROOT, require_ptbxl=False)
    PTBXL_OK = False
# Results from earlier sessions are reused, so the PTB-XL record pool must not change
# between sessions: stop if this session found PTB-XL somewhere else than before.
_prev = io.load_json("logs", "dataset_discovery.json") if io.path("logs", "dataset_discovery.json").exists() else None
_old = (((_prev or {}).get("ptbxl_paths") or {}).get("dir")
        if (_prev or {}).get("ptbxl_available") else None)   # only a PTB-XL that was usable
_new = (discovery.get("ptbxl_paths") or {}).get("dir")
if _old and _new and str(_old) != str(_new) and os.environ.get("ECG_ALLOW_PTBXL_CHANGE") != "1":
    raise RuntimeError(f"PTB-XL folder changed: earlier sessions used {_old}, this one found {_new}. "
                       "Reused PTB-XL results would no longer match. Set ECG_PTBXL_DIR to the old "
                       "folder, or ECG_ALLOW_PTBXL_CHANGE=1 to accept the change deliberately.")
io.save_json(discovery, "logs", "dataset_discovery.json")
""")

md("## 6. MIT-BIH loading and 10-11. splitting")
code("""
from src.data.mitbih import load_mitbih, class_weights
data = load_mitbih(discovery["mitbih_paths"]["train_csv"],
                   discovery["mitbih_paths"]["test_csv"],
                   val_fraction=cfg.data.val_fraction,
                   seed=cfg.experiment.seeds[0],
                   expected_length=cfg.representation.input_length)
summary = data.summary()
io.save_json(summary, "logs", "data_summary.json")
print(summary["shapes"])
print(summary["class_distribution"]["train"])
print("\\nSPLIT CAVEAT:", data.split_info.caveat)
""")

md("## 7-8. PTB-XL waveform verification and preprocessing into the shared representation")
code("""
from src.data.ptbxl import load_ptbxl_ood
X_ood, ood_summary, ood_record_ids = None, None, None
if PTBXL_OK:
    ood = load_ptbxl_ood(discovery["ptbxl_paths"], discovery["ptbxl"], cfg,
                         seed=cfg.experiment.seeds[0])
    X_ood, ood_summary = ood.X, ood.summary()
    ood_record_ids = ood.record_ids      # cluster unit for the record-level bootstrap
    io.save_json(ood_summary, "logs", "ptbxl_ood_summary.json")
    print(ood_summary)
""")

code("""
# Input-consistency assertion: both datasets must be in the SAME representation.
from src.preprocessing.signal_ops import validate_batch
for name, arr in [("MIT-BIH train", data.X_train), ("MIT-BIH test", data.X_test)] + \\
                 ([("PTB-XL OOD", X_ood)] if X_ood is not None else []):
    ok, issues = validate_batch(arr, cfg.representation.input_length, name)
    print(f"{name:<16} {arr.shape}  valid={ok}  {issues if issues else ''}")
    assert ok, issues
""")

md("## 9. Exploratory data analysis")
code("""
import numpy as np
from src.visualization import figures as F
names = list(cfg.data.class_names)
counts = {sp: {int(k): int(v) for k, v in
               zip(*np.unique(getattr(data, f"y_{sp}"), return_counts=True))}
          for sp in ("train", "val", "test")}
F.fig_class_distribution(counts, names, io.results / "figures")
F.fig_example_signals(data.X_test, data.y_test, names, io.results / "figures",
                      fs=cfg.representation.sampling_rate)
imb = max(counts["train"].values()) / min(counts["train"].values())
print(f"imbalance ratio (max/min class): {imb:.1f} : 1")
print("class weights:", np.round(class_weights(data.y_train, cfg.data.num_classes,
                                 cfg.training.class_weight_power), 3))
""")

md("""
## Sanity check before any expensive training

Runs the whole pipeline on a small synthetic set. If this fails, stop and fix it -
do not burn GPU hours on a broken pipeline.
""")
code("""
!cd "{PROJECT_DIR}" && python tests/sanity_check.py 2>&1 | tail -25
""")

md("## Imbalance strategy selection (validation only)")
code("""
from experiments.run_sweeps import select_imbalance_strategy
imb_sel = select_imbalance_strategy(data, cfg, io, device, seed=cfg.experiment.seeds[0],
                                    epochs=min(10, cfg.training.epochs))
""")

md("## 11-12. Baseline and proposed-model training")
code("""
from experiments.run_experiment import run_single, run_svm
main_result = run_single("ECGNet", cfg.experiment.seeds[0], data, cfg, io, device,
                         X_ood=X_ood, resume=True)
""")
code("""
baseline_results = [run_single(m, cfg.experiment.seeds[0], data, cfg, io, device,
                               X_ood=X_ood, resume=True)
                    for m in ("PlainCNN1D", "BiLSTM", "ResNet1D")]
svm_result = run_svm(cfg.experiment.seeds[0], data, cfg, io, X_ood=X_ood, resume=True)
""")

md("## 13-15. Main evaluation, MC-Dropout and the rejection mechanism")
code("""
m = main_result["test_metrics"]
print(f"macro-F1            {m['macro_f1']:.4f}")
print(f"balanced accuracy   {m['balanced_accuracy']:.4f}")
print(f"accuracy            {m['accuracy']:.4f}")
r = main_result["rejection"]
print(f"\\ncoverage            {r['coverage']:.4f}")
print(f"accuracy @ 100% cov {r['full_accuracy']:.4f}")
print(f"selective accuracy  {r['selective_accuracy']:.4f}")
print(f"gain                {r['accuracy_gain_from_rejection']:+.4f}")
print(f"hypothesis supported: {r['hypothesis_supported']}")
print("\\naccuracy at fixed coverage:", main_result["accuracy_at_coverage"])
""")

md("## 16. Out-of-distribution / cross-dataset evaluation")
code("""
if main_result["ood"]:
    d = main_result["ood"]["detection"]
    print(f"AUROC       {d['auroc']:.4f}   (0.5 = chance)")
    print(f"AUPRC       {d['auprc']:.4f}   (baseline rate {d['auprc_baseline_rate']:.3f})")
    print(f"FPR@95TPR   {d['fpr_at_95tpr']}")
    print(f"ID  {d['score_name']}: {d['id_mean']:.4f} +/- {d['id_std']:.4f}")
    print(f"OOD {d['score_name']}: {d['ood_mean']:.4f} +/- {d['ood_std']:.4f}")
    print(f"Cohen's d   {d['cohens_d']:+.3f}")
    print(f"uncertainty higher on PTB-XL: {d['ood_uncertainty_higher']}")
    print(f"beats still accepted under the frozen policy: "
          f"{main_result['ood']['ood_accept_rate_under_frozen_policy']:.3f}")
    print("\\n" + d["interpretation_note"])
else:
    print("PTB-XL unavailable - OOD arm skipped.")
""")

md("""
### 16b. Class-matched OOD analysis (run this before interpreting any OOD number)

The uncorrected AUROC compares ALL MIT-BIH test beats against a random PTB-XL
sample. Those differ in two ways at once: domain, and class composition. MIT-BIH
test is ~17% pathological; a random PTB-XL sample is mostly sinus rhythm. Models
are uncertain on pathological beats and confident on normal ones, so the class mix
alone drags external uncertainty down and can push AUROC below 0.5 for reasons
that have nothing to do with domain shift.

This cell holds class composition fixed (normal beats on both sides) so whatever
separation survives is attributable to domain. It is self-contained: it rebuilds
the model from its saved checkpoint, so it works in a fresh session without
re-running the training cells.
""")
code("""
from src.uncertainty.ood_matched import run_matched_ood_analysis

if PTBXL_OK and X_ood is not None:
    matched = run_matched_ood_analysis(
        main_result["experiment_id"], data, X_ood, cfg, io, device,
        discovery=discovery)          # normal-only beats loaded automatically
else:
    matched = None
    print("PTB-XL unavailable - class-matched analysis skipped.")
""")

md("""
Reading the output:

* **class-matched AUROC near 0.5** - uncertainty genuinely fails to flag this
  domain shift. That is the finding; report it.
* **class-matched clearly above the uncorrected value** - the uncorrected number
  was driven by class composition, not by domain. Report the matched value as the
  headline and the uncorrected one as the confounded comparison.
* **external predictions dominated by N** - confirms the composition effect
  directly.
""")

md("""
### Restricted supervised probe: NORM-only PTB-XL records

The only supervised claim PTB-XL supports here is class-N sensitivity on records whose
sole diagnostic statement is NORM. This is *not* a multi-class accuracy result.
""")
code("""
if PTBXL_OK:
    from src.data.ptbxl import load_ptbxl_norm_probe
    from src.training.trainer import predict_logits
    from src.models.architectures import build_model
    import torch
    X_norm, y_norm, prov = load_ptbxl_norm_probe(discovery["ptbxl_paths"],
                                                 discovery["ptbxl"], cfg,
                                                 max_records=300)
    model = build_model("ECGNet", cfg).to(device)
    ck = torch.load(io.checkpoint_path(main_result["experiment_id"]).with_suffix(".best.pt"),
                    map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    preds = predict_logits(model, X_norm, device, cfg.training.eval_batch_size).argmax(1)
    print(prov)
    print(f"\\nClass-N sensitivity on NORM-only PTB-XL beats: {(preds == 0).mean():.4f}")
    io.save_json({**prov, "n_sensitivity": float((preds == 0).mean())},
                 "logs", "ptbxl_norm_probe.json")
""")

md("## 17. Calibration")
code("""
c0 = main_result["calibration_raw"]
c1 = main_result["calibration_temperature_scaled"]
print(f"ECE  raw {c0['ece']:.4f}" + (f" -> temp-scaled {c1['ece']:.4f}" if c1 else ""))
print(f"Brier    {c0['brier']:.4f}   NLL {c0['nll']:.4f}")
print(f"mean confidence {c0['mean_confidence']:.4f} vs accuracy {c0['accuracy']:.4f} "
      f"(gap {c0['overconfidence_gap']:+.4f})")
print(main_result["temperature"])
""")

md("## 18. Ablation study")
code("""
from experiments.run_sweeps import run_ablation, aggregate_by_model
ablation_rows = run_ablation(data, cfg, io, device, X_ood=X_ood,
                             seeds=list(cfg.experiment.seeds), deadline=DEADLINE)
_exp_abl = 5 * len(cfg.experiment.seeds)
if len(ablation_rows) < _exp_abl:
    raise RuntimeError(f"STOPPED EARLY: ablation {len(ablation_rows)}/{_exp_abl} runs done. "
                       f"Outputs are saved. Add this session's output as an input and re-run.")
agg_ablation = aggregate_by_model(ablation_rows, key="variant")
for v, a in agg_ablation.items():
    print(f"{v:<26} macro-F1 {a['macro_f1']['mean']:.4f} +/- {a['macro_f1']['std']:.4f}")

from experiments.run_sweeps import ablation_statistics
print()
print("paired effect of each added component (seed-matched):")
abl_stats = ablation_statistics(ablation_rows, io)
""")

md("""
## 19. Multi-seed experiments

10 seeds by default. Fewer than 6 makes the two-sided Wilcoxon test unable to reach
p < 0.05 at all; the statistics module warns when that happens.
""")
code("""
from experiments.run_sweeps import run_multiseed
rows = run_multiseed(data, cfg, io, device, X_ood=X_ood, resume=True, deadline=DEADLINE)
_exp_rows = 4 * len(cfg.experiment.seeds) + 3
if len(rows) < _exp_rows:
    raise RuntimeError(f"STOPPED EARLY: multi-seed {len(rows)}/{_exp_rows} runs done. "
                       f"Outputs are saved. Add this session's output as an input and re-run.")
agg_models = aggregate_by_model(rows, key="model")
for name, a in agg_models.items():
    print(f"{name:<12} macro-F1 {a['macro_f1']['mean']:.4f} +/- {a['macro_f1']['std']:.4f} "
          f"(n={a['macro_f1']['n']})")
""")

md("## 20. Statistical analysis")
code("""
from experiments.run_sweeps import statistical_analysis, rejection_hypothesis_test
stats_out = statistical_analysis(rows, io, metric="macro_f1")
print()
rej_test = rejection_hypothesis_test(rows, io)
""")

md("""
## 20c. Class-matched OOD across all architectures

The paper's central claim is about whether predictive entropy flags external data
once class composition is held fixed. Section 16b answers that for one model; this
answers it for every architecture and seed, with a paired test of whether matching
moves AUROC systematically. Inference only - reuses the saved checkpoints.
""")
code("""
from src.data.ptbxl import load_ptbxl_norm_probe
from src.uncertainty.ood_matched import run_matched_ood_sweep

ood_sweep = None
if PTBXL_OK and X_ood is not None:
    X_normal, _, normal_prov = load_ptbxl_norm_probe(
        discovery["ptbxl_paths"], discovery["ptbxl"], cfg, max_records=1000)
    print(f"normal-only external beats: {len(X_normal)} "
          f"from {normal_prov['n_records_used']} records")
    io.save_json(normal_prov, "logs", "ptbxl_normal_set_for_sweep.json")
    ood_sweep = run_matched_ood_sweep(rows, data, X_ood, X_normal, cfg, io, device)
""")

md("## 21. Publication figures")
code("""
import numpy as np
figdir = io.results / "figures"
best_id = main_result["experiment_id"]
hist = io.load_json("logs", f"{best_id}_history.json")
F.fig_training_curves(hist, figdir)
F.fig_confusion_matrix(main_result["test_metrics"]["confusion_matrix"], names, figdir)
F.fig_per_class(main_result["test_metrics"]["per_class"], figdir)
F.fig_reliability(c0["reliability_bins"], c0["ece"], figdir)
F.fig_model_comparison({k: v["macro_f1"] for k, v in agg_models.items()},
                       "macro_f1", figdir)
F.fig_ablation({k: v["macro_f1"] for k, v in agg_ablation.items()}, "macro_f1", figdir)

t = np.load(io.path("predictions", f"{best_id}_test.npz"))
F.fig_accuracy_vs_confidence(t["confidence"], t["y_pred"] == t["y_true"], figdir)
# Risk-coverage for every architecture, so the selective-prediction claim is not
# made from a single model. Falls back to the proposed model alone if a result
# file is missing.
rc_curves = {}
for _m in sorted({r["model"] for r in rows if r.get("model") != "SVM"}):
    _cand = [r for r in rows if r["model"] == _m and r.get("experiment_id")]
    if not _cand:
        continue
    try:
        _res = io.load_json("logs", f"{_cand[0]['experiment_id']}_result.json")
        if _res and _res.get("risk_coverage"):
            rc_curves[_m] = _res["risk_coverage"]
    except Exception:
        pass
rc_curves = rc_curves or {"ECGNet": main_result["risk_coverage"]}
F.fig_risk_coverage(rc_curves, figdir)
if main_result["ood"]:
    o = np.load(io.path("predictions", f"{best_id}_ood.npz"))
    F.fig_uncertainty_distributions(t["score"], o["scores"],
                                    cfg.uncertainty.primary_score, figdir)
    F.fig_ood_roc(t["score"], o["scores"], main_result["ood"]["detection"]["auroc"], figdir)
if ood_sweep:
    F.fig_class_matched_ood(ood_sweep, figdir)
print(f"{len(list(figdir.glob('*.png')))} figures written to {figdir}")
""")

md("## 22. Publication tables")
code("""
from src.evaluation.tables import build_all_tables
from src.evaluation.tables import table8_class_matched_ood
tables = build_all_tables(discovery, summary, ood_summary, cfg, io,
                          agg_models, agg_ablation, main_result)
if ood_sweep:
    tables["table8"] = table8_class_matched_ood(ood_sweep, io)
from src.evaluation.tables import table9_imbalance_calibration
tables["table9"] = table9_imbalance_calibration(imb_sel, io)
for k, df in tables.items():
    print(f"\\n=== {k} ===")
    print(df.to_string(index=False))
""")

md("## 20b. Data leakage audit")
code("""
from src.evaluation.leakage_audit import run_leakage_audit, print_audit
audit = run_leakage_audit(data, cfg,
                          policy_fitted_on=main_result["rejection_policy"]["fitted_on"],
                          temperature_fitted_on=(main_result["temperature"] or {}).get("fitted_on"))
print_audit(audit)
io.save_json(audit, "statistics", "leakage_audit.json")
""")

md("""
# Part II - Revision experiments

Everything above answers the original submission. The four sections below exist because
reviewers asked for them, and each one is independent of the others: if a dataset is not
attached, that section records why and the rest still runs.

* **25** Classical baselines on the same handcrafted features, tuned on validation only.
  Answers "is the SVM weak because the method is weak, or because it was not tuned?"
* **26** OOD-detector benchmark: Mahalanobis, k-NN, GDA density, energy, MSP, MC entropy,
  mutual information, last-layer Laplace, and deep ensembles - all from the checkpoints
  already trained, with record-level bootstrap intervals. No retraining.
* **27** Externally annotated datasets (INCART, SVDB). These carry real beat labels, so
  class-matched detection can be measured for *every* AAMI class rather than normal-only,
  and an inter-patient protocol becomes possible.
* **28** Compute cost per decision, so the uncertainty machinery is priced.
""")

md("""
## 25. Classical baselines, tuned on validation

The SVM in Table 2 scores far below the neural models. Before that becomes a claim about
classical methods, the comparison has to be fair: the same handcrafted representation,
a real hyper-parameter grid, and selection on validation macro-F1 only.
""")
code("""
from src.models.classical import select_and_fit
from src.models.svm_baseline import extract_features as handcrafted
from src.evaluation.metrics import classification_metrics

F_tr = handcrafted(data.X_train)
F_va = handcrafted(data.X_val)
F_te = handcrafted(data.X_test)

classical_rows = []
for nm in ("LogReg", "DecisionTree", "RandomForest", "MLP"):
    r = select_and_fit(nm, F_tr, data.y_train, F_va, data.y_val)
    te = classification_metrics(data.y_test, r["model"].predict(F_te),
                                num_classes=len(cfg.data.class_names))
    classical_rows.append({"model": nm, "best_params": str(r["best_params"]),
                           "val_macro_f1": r["val_macro_f1"],
                           "test_macro_f1": te["macro_f1"],
                           "test_balanced_accuracy": te["balanced_accuracy"]})
    print(f"{nm:<14} val {r['val_macro_f1']:.4f}  test {te['macro_f1']:.4f}  {r['best_params']}")

import pandas as pd
if classical_rows:
    io.save_csv(pd.DataFrame(classical_rows), "tables", "revision_classical_baselines.csv")
else:
    print("no classical baseline rows produced")
""")

md("""
## 26. OOD-detector benchmark

Predictive entropy is one detector among many, and the reviewers were right that a single
detector cannot carry a cross-dataset claim. This runs the standard families against the
same checkpoints and the same external beats, reports AUROC on all beats and on the
class-matched subset, and attaches a record-level cluster bootstrap interval - beats from
one record are not independent samples.

Inference only. It reuses the checkpoints from section 19, so nothing is retrained.
""")
code("""
from experiments.revision_detectors import run_detector_benchmark

# Part II is inference over every checkpoint x every detector x the bootstrap, which
# takes hours. Its budget is counted from the moment THIS CELL starts and is completely
# independent of the training deadline above: an expired training budget never prevents
# Part II from running. Rows are written to disk after each checkpoint, and a re-run
# resumes from them, so an interruption costs at most one checkpoint.
PART2_DEADLINE = time.time() + PART2_BUDGET_HOURS * 3600
if time.time() > DEADLINE:
    print("training budget already spent - Part II still runs on its own budget")
print(f"Part II budget: {PART2_BUDGET_HOURS} h from now "
      f"(resumes from any rows already saved)")

detector_df = None
if PTBXL_OK and X_ood is not None:
    external_sets = {"PTB-XL": (X_ood, None, ood_record_ids)}
    detector_df = run_detector_benchmark(rows, data, external_sets, cfg, io, device,
                                         n_boot=1000, deadline=PART2_DEADLINE)
    if detector_df.empty:
        print("No detector rows produced - raise PART2_BUDGET_HOURS and re-run this cell.")
    else:
        # NB: named det_summary, not summary - `summary` already holds the MIT-BIH
        # data summary from section 6 and goes into the run manifest.
        det_summary = (detector_df.groupby(["external", "detector"])
                                  [["auroc_all", "auroc_normal_only"]].mean().round(4))
        print(det_summary.to_string())
        print()
        print("auroc_normal_only is the class-matched number. Compare it with auroc_all:")
        print("a detector that only looks good before matching is reading class composition,")
        print("not domain shift.")
        print(f"checkpoints scored: {len(detector_df.attrs.get('models_scored', []))}"
              f"  complete: {detector_df.attrs.get('complete')}")
else:
    print("PTB-XL not available - detector benchmark skipped (recorded as n/a).")
""")

md("""
## 27. Externally annotated datasets: INCART and SVDB

PTB-XL answers "does the model notice a new domain?" but cannot answer "does it still
classify correctly there?", because its diagnoses are record-level. INCART and SVDB carry
beat-by-beat annotations in the same AAMI scheme as MIT-BIH, so both questions can be
asked and class matching is no longer restricted to normal beats.

**Off Kaggle** the cell downloads the records it needs into `DATA_ROOT/physionet` (or
uses a copy you placed under `DATA_ROOT`). **On Kaggle, attach them as datasets.** Downloading INCART from PhysioNet pulls 75 records of
30-minute 12-lead signal - of the order of 1.6 GB. The loader below bounds any download
to `MAX_ANNOTATED_RECORDS` records with per-record timeouts and retries, but attaching a
mirror as an input is far faster and does not need notebook internet.

This section is **independently runnable**: after the setup and restore cells (1-3c) and
the data cells, run section 27 on its own. It needs no training. Records are cached one
at a time, so an interrupted run resumes where it stopped.
""")
code("""
from experiments.run_annotated import run_annotated_section

# Bounds. Local copies are used first (anything under DATA_ROOT whose folder name
# mentions incart / svdb); otherwise up to MAX_ANNOTATED_RECORDS records are downloaded
# from PhysioNet into DATA_ROOT/physionet, with per-record timeouts and retries.
# 0 = every record. Off Kaggle all 75 INCART and 78 SVDB records are used (about 1 GB).
MAX_ANNOTATED_RECORDS = int(os.environ.get("ECG_MAX_ANNOTATED_RECORDS", 20 if ON_KAGGLE else 0))
MAX_BEATS_PER_RECORD = int(os.environ.get("ECG_MAX_BEATS_PER_RECORD", 1500))
ALLOW_ANNOTATED_DOWNLOAD = os.environ.get("ECG_ALLOW_DOWNLOAD", "1") != "0"
ANNOTATED_WORK_DIR = (WORK_ROOT / "physionet") if ON_KAGGLE else (DATA_ROOT / "physionet")
try:
    ANNOTATED_WORK_DIR.mkdir(parents=True, exist_ok=True)
except OSError:                                  # data folder read-only -> use outputs
    ANNOTATED_WORK_DIR = OUTPUT_ROOT / "physionet"
    ANNOTATED_WORK_DIR.mkdir(parents=True, exist_ok=True)

annotated = run_annotated_section(
    cfg, io, data, rows, device,
    deadline=PART2_DEADLINE,
    dbs=("incart", "svdb"),
    max_records=MAX_ANNOTATED_RECORDS,
    allow_download=ALLOW_ANNOTATED_DOWNLOAD,
    search_root=str(DATA_ROOT),
    work_dir=str(ANNOTATED_WORK_DIR),
    download_timeout_s=900.0 if ON_KAGGLE else 7200.0,
    per_record_timeout_s=120.0 if ON_KAGGLE else 600.0,
    max_beats_per_record=MAX_BEATS_PER_RECORD,
    n_boot=1000,
)
annotated_report = annotated["report"]
beat_sets = annotated["beat_sets"]
detector_df_annotated = annotated["detector_df"]

print()
for db, r in annotated_report.items():
    print(f"{db:<8} {r['status']:<16} beats={r.get('beats', 0):<7} "
          f"source={r.get('source_status')}")
""")

md("""
### 27b. Class-matched detection on every AAMI class

With real beat labels the restriction to normal-only disappears. `mixture_decomposition`
splits the all-beats AUROC into per-class detection terms and the part that comes purely
from the two datasets having different class mixes.
""")
code("""
from src.data.beat_annotated import record_label_broadcast_error

if detector_df_annotated is not None and not detector_df_annotated.empty:
    cols = ["auroc_all", "auroc_stratified", "composition_bias"]
    ann_only = detector_df_annotated[
        detector_df_annotated["external"].isin(beat_sets.keys())]
    print(ann_only.groupby(["external", "detector"])[cols].mean().round(4).to_string())
    print()
    print("composition_bias is how much of auroc_all comes from class mix alone.")
    print("auroc_stratified is what survives once that is removed.")
    for db, bs in beat_sets.items():
        br = record_label_broadcast_error(bs, target_class=2)
        print(f"{db}: broadcasting a record-level 'V' label to every beat would mislabel "
              f"{br['mislabel_rate']:.1%} of them")
else:
    print("No annotated detector rows. Check the per-database status above:")
    print("  DATASET_UNAVAILABLE - not attached and not downloadable; attach the mirror")
    print("  PARTIAL             - ran out of time budget; re-run to continue")
    print("Section 26 (PTB-XL) is unaffected and its results are already saved.")
""")

md("""
## 28. Compute cost per decision

MC dropout costs a forward pass per sample and an ensemble costs one per member. A
reliability gain that triples inference cost is a different proposition from a free one,
so the price is measured rather than assumed.
""")
code("""
from src.evaluation.compute_cost import benchmark_model, hardware_report
from src.models.architectures import build_model

cost_rows = benchmark_model("ECGNet", build_model("ECGNet", cfg), device,
                            mc_samples=cfg.uncertainty.mc_samples,
                            ensemble_members=[build_model("ECGNet", cfg) for _ in range(5)],
                            batches=(1, 256))
import pandas as pd
cost_df = pd.DataFrame(cost_rows)
print(cost_df.to_string(index=False))
io.save_csv(cost_df, "tables", "revision_compute_cost.csv")
io.save_json(hardware_report(), "logs", "revision_hardware.json")
""")

md("""
## 29. Train / validation / test performance of every checkpoint

Reviewer 4 asked for training-set performance alongside test performance, so that
overfitting can be judged. Every trained checkpoint is re-evaluated deterministically on
all three splits. Inference only.
""")
code("""
from experiments.revision_extra import train_val_test_table
tvt = train_val_test_table(rows, data, cfg, io, device)
if not tvt["summary"].empty:
    print(tvt["summary"].to_string(index=False))
    print()
    print("gap_train_minus_test_macro_f1 near 0 = no material overfitting.")
""")

md("""
## 30. Is the MIT-BIH test set 'familiar' to the model?

The original manuscript argued that the intra-patient test split is more familiar to
the model than external data (Reviewer 3, point 4, said this was asserted rather than
measured). This measures it: the distance from each beat to its nearest training beat,
in raw input space (no model involved) and in each architecture's feature space.

* test distances comparable to validation and to train-to-train distances -> the test
  split is familiar (same patients, same recording conditions);
* `auroc_vs_test` for PTB-XL well above 0.5 -> external beats are farther from the
  training data than test beats, by distance alone.
""")
code("""
from experiments.revision_extra import familiarity_analysis
fam_df = familiarity_analysis(rows, data, X_ood, cfg, io, device)
print(fam_df[["space", "model", "set", "median_nn_distance",
              "frac_closer_than_typical_train_neighbour", "auroc_vs_test"]]
      .round(4).to_string(index=False))
""")

md("""
# Part III - technical reviewer points that need new training or new data

Parts I and II reuse the 97 original runs. The points below cannot be answered from
those checkpoints, so this part trains new models. Nothing already trained is retrained:
every run has a deterministic id and is skipped when its result and weights exist.

| Section | Reviewer point | New training |
|---|---|---|
| 32 | R4.4 hyper-parameter tuning | random search on validation, every architecture |
| 33 | R4.4, R2.2, R3.2 tuned models + published baselines | tuned retraining (5 seeds), Kachuee 2018 and Acharya 2017 |
| 34 | R1.1 SNGP | SNGP-ResNet1D (5 seeds) |
| 35 | R1.1, R3.2 detector benchmark on the new checkpoints | inference only |
| 36 | patient-independent evaluation | raw MIT-BIH, de Chazal DS1/DS2, tuning + 8 models x 5 seeds |
| 37 | shift detection for inter-patient models | inference only |
| 38 | R1.2, R3.3 all-class beat-level accuracy on INCART/SVDB | inference only |

Every section records COMPLETE / PARTIAL / FAILED / SKIPPED in
`logs/round2_sections.json`. A failure in one section does not stop the others.
""")
code("""
from experiments import round2 as R2
from experiments.revision_detectors import run_detector_benchmark

RUN_PART3 = os.environ.get("ECG_RUN_PART3", "1") != "0"
PART3_BUDGET_HOURS = float(os.environ.get("ECG_PART3_HOURS", 3.0 if ON_KAGGLE else 96))
PART3_DEADLINE = time.time() + PART3_BUDGET_HOURS * 3600
HPO_TRIALS = int(os.environ.get("ECG_HPO_TRIALS", 12))        # per architecture, intra-patient
DS_HPO_TRIALS = int(os.environ.get("ECG_DS_HPO_TRIALS", 8))   # per architecture, DS1/DS2
HPO_EPOCHS = int(os.environ.get("ECG_HPO_EPOCHS", 30))
NEW_SEEDS = list(range(int(os.environ.get("ECG_NEW_SEEDS", 5))))
PUB_SEEDS = list(cfg.experiment.seeds)                        # same 10 seeds as the originals
ALL_ARCHS = list(R2.OUR_MODELS) + list(R2.PUBLISHED)

# External sets shared by the Part III sections
EXT_INTRA = {}
if PTBXL_OK and X_ood is not None:
    EXT_INTRA["PTB-XL"] = (X_ood, None, ood_record_ids)
for _db, _bs in (beat_sets or {}).items():
    EXT_INTRA[_db] = (_bs.X, _bs.y, _bs.record)

CFG_BY_LABEL = {m: cfg for m in R2.OUR_MODELS}     # config each checkpoint was trained with
intra_rows, sngp_rows, ds_rows, ds = [], [], [], None
print(f"Part III: {'ON' if RUN_PART3 else 'OFF (ECG_RUN_PART3=0)'} | budget {PART3_BUDGET_HOURS} h | "
      f"HPO {HPO_TRIALS}/{DS_HPO_TRIALS} trials x {HPO_EPOCHS} epochs | new seeds {NEW_SEEDS}")
print("REUSED, not retrained: the 40 main runs (4 architectures x 10 seeds) are the "
      "'default configuration' arm; ablation, SVM and Part II results stay as they are.")
print("external sets available:", list(EXT_INTRA) or "none")
""")

md("""
## 32. Validation-based hyper-parameter search (Reviewer 4, point 4)

Random search over learning rate, weight decay, dropout, batch size and class-weight
exponent, scored on **validation** macro-F1 only. Trial 0 is the configuration the original
runs used, so the table shows directly whether tuning found anything better. One seed per
trial; the seed-to-seed spread of the original runs (Table 2) is the yardstick for whether a
validation gain is real, and section 33 tests that on fresh seeds.
""")
code("""
best_intra = {}
if RUN_PART3:
    with R2.section(io, "32_hpo_intra") as sec:
        best_intra = R2.hpo_search(ALL_ARCHS, data, cfg, io, device, "intra",
                                   n_trials=HPO_TRIALS, epochs=HPO_EPOCHS,
                                   deadline=PART3_DEADLINE)
        for m, b in best_intra.items():
            print(f"{m:<12} best val macro-F1 {b['val_macro_f1']:.4f} "
                  f"(default {b['default_val_macro_f1']}) {'= default' if b['is_default'] else b['hp']}")
        if any(b["n_trials"] < HPO_TRIALS for b in best_intra.values()) or len(best_intra) < len(ALL_ARCHS):
            sec.partial("not every architecture has all its trials")
""")

md("""
## 33. Tuned models and published baselines on the same split (R4.4, R2.2, R3.2)

* **Tuned** - each architecture retrained with its best validation configuration on
  fresh seeds, compared seed-for-seed with the original (default) runs. If the search kept
  the default configuration the original runs are reused, not retrained.
* **Published baselines** - Kachuee et al. 2018 (whose paper released this exact Kaggle
  beat format) and Acharya et al. 2017, re-implemented layer for layer, trained (a) under
  the shared protocol, (b) tuned with the same search budget as our models, and, for
  Kachuee, (c) under its published optimiser recipe.
""")
code("""
if RUN_PART3:
    with R2.section(io, "33_tuned_and_published_intra") as sec:
        best_intra = best_intra or R2.load_best_hp(io, "intra")
        default_rows = [dict(r, label=r["model"], protocol="intra-default", reused=True)
                        for r in rows if not r.get("variant") and r["model"] in R2.OUR_MODELS]
        arms, reused_tuned = [], []
        for m in ALL_ARCHS:
            b = best_intra.get(m)
            if m in R2.PUBLISHED:
                arms.append(dict(model=m, cfg=cfg, seeds=PUB_SEEDS, tag="", label=m,
                                 protocol="intra-shared-protocol", table="round2_intra_runs"))
                CFG_BY_LABEL[m] = cfg
            if b is None:
                continue
            if b["is_default"]:
                src = [r for r in default_rows if r["model"] == m and r["seed"] in NEW_SEEDS]
                if m in R2.PUBLISHED:
                    src = None          # filled from the default arm after it runs
                reused_tuned.append((m, src))
                CFG_BY_LABEL[f"{m}-tuned"] = cfg
                continue
            c = R2.apply_hp(cfg, b["hp"])
            k = R2.hp_key(b["hp"])
            CFG_BY_LABEL[f"{m}-tuned"] = c
            arms.append(dict(model=m, cfg=c, seeds=NEW_SEEDS, tag=f"tuned_{k}", label=f"{m}-tuned",
                             protocol="intra-tuned", hp_key=k, table="round2_intra_runs"))
        kc = R2.kachuee_published_cfg(cfg, len(data.y_train))
        CFG_BY_LABEL["Kachuee2018-published-protocol"] = kc
        arms.append(dict(model="Kachuee2018", cfg=kc, seeds=NEW_SEEDS, tag="pubprot",
                         label="Kachuee2018-published-protocol", protocol="published recipe",
                         table="round2_intra_runs"))
        new_rows = R2.run_protocol(arms, data, io, device, X_ood=X_ood, deadline=PART3_DEADLINE)
        for m, src in reused_tuned:
            if src is None:
                src = [r for r in new_rows if r["label"] == m and r["seed"] in NEW_SEEDS]
            new_rows += [dict(r, label=f"{m}-tuned", protocol="intra-tuned (search kept default)",
                              reused=True) for r in src]
        intra_rows = default_rows + new_rows
        summ = R2.summarise(intra_rows, io, "round2_intra_summary")
        print(summ.to_string(index=False))
        pairs = [(f"{m}-tuned", m) for m in ALL_ARCHS] + \\
                [("ECGNet-tuned", f"{m}-tuned") for m in ALL_ARCHS if m != "ECGNet"] + \\
                [("Kachuee2018-published-protocol", "Kachuee2018")]
        print(R2.compare_arms(intra_rows, pairs, io, "round2_intra_paired").to_string(index=False))
""")

md("""
## 34. SNGP (Reviewer 1, point 1)

Spectral-normalised ResNet1D with a random-Fourier-feature Gaussian-process output layer
(Liu et al., 2020). Its Laplace covariance is fitted on the training set at the selected
checkpoint. It uses the optimiser settings tuned for ResNet1D in section 32. Scored with the
same composition-aware detection analysis as every other detector.
""")
code("""
if RUN_PART3:
    with R2.section(io, "34_sngp_intra") as sec:
        b = (best_intra or R2.load_best_hp(io, "intra")).get("ResNet1D")
        hp = b["hp"] if b else R2.DEFAULT_HP
        c = R2.apply_hp(cfg, hp)
        CFG_BY_LABEL["SNGP-ResNet1D"] = c
        sngp_rows = R2.run_protocol([dict(model="SNGP_ResNet1D", cfg=c, seeds=NEW_SEEDS,
                                          tag=f"sngp_{R2.hp_key(hp)}", label="SNGP-ResNet1D",
                                          protocol="intra-sngp", table="round2_sngp_runs")],
                                    data, io, device, X_ood=X_ood, deadline=PART3_DEADLINE)
        print(R2.summarise(sngp_rows, io, "round2_sngp_summary").to_string(index=False))
        if EXT_INTRA:
            sd = R2.sngp_detection(sngp_rows, data, EXT_INTRA, c, io, device, n_boot=1000)
            print(sd.groupby(["external", "detector"])[["auroc_all", "auroc_normal_only",
                  "auroc_stratified"]].mean().round(4).to_string())
        else:
            sec.partial("no external set available for SNGP detection")
""")

md("""
## 35. Detector benchmark on the new checkpoints

Section 26 scored the original checkpoints. This adds the tuned and published-baseline
checkpoints against the same external sets, so the uncertainty comparison includes them.
""")
code("""
if RUN_PART3:
    with R2.section(io, "35_detectors_new_intra") as sec:
        new_ck = [dict(r, _cfg=CFG_BY_LABEL.get(r["label"], cfg)) for r in intra_rows
                  if not r.get("reused") and r["model"] != "SNGP_ResNet1D"]
        if not EXT_INTRA:
            sec.skipped("no external set available")
        elif not new_ck:
            sec.skipped("no new checkpoints (section 33 did not run)")
        else:
            d35 = run_detector_benchmark(new_ck, data, EXT_INTRA, cfg, io, device, n_boot=1000,
                                         deadline=PART3_DEADLINE,
                                         table_prefix="round2_detector_benchmark_intra")
            if not d35.attrs.get("complete"):
                sec.partial("detector sweep incomplete - re-run to resume")
""")

md("""
## 36. Patient-independent evaluation: raw MIT-BIH, DS1/DS2

The Kaggle mirror has no patient identifiers, so every number above is intra-patient. This
section downloads the raw MIT-BIH Arrhythmia Database (48 records, about 100 MB) and applies
the standard de Chazal et al. (2004) inter-patient split: DS1 for training (validation
records held out from DS1), DS2 (22 different patients) for testing, paced records excluded,
four AAMI classes N, S, V, F. Every architecture is tuned on DS1 validation and trained on 5
seeds; results are reported per class as sensitivity and positive predictivity.
""")
code("""
if RUN_PART3:
    with R2.section(io, "36_ds12") as sec:
        cfg_ds = R2.ds12_cfg(cfg)
        ds, ds_summary = R2.prepare_ds12(cfg, io, DATA_ROOT, ANNOTATED_WORK_DIR,
                                         allow_download=ALLOW_ANNOTATED_DOWNLOAD)
        if ds is None:
            sec.skipped(f"raw MIT-BIH not available: {ds_summary.get('source_status')}, "
                        f"missing {len(ds_summary.get('missing_records', []))} DS1/DS2 records")
        else:
            best_ds = R2.hpo_search(ALL_ARCHS, ds, cfg_ds, io, device, "ds12",
                                    n_trials=DS_HPO_TRIALS, epochs=HPO_EPOCHS,
                                    deadline=PART3_DEADLINE)
            arms = []
            for m in ALL_ARCHS:
                hp = best_ds[m]["hp"]
                c = R2.apply_hp(cfg_ds, hp)
                CFG_BY_LABEL[f"{m}-DS12"] = c
                arms.append(dict(model=m, cfg=c, seeds=NEW_SEEDS, tag=f"ds12_{R2.hp_key(hp)}",
                                 label=f"{m}-DS12", protocol="inter-patient", table="round2_ds12_runs"))
            hp = best_ds["ResNet1D"]["hp"]
            CFG_BY_LABEL["SNGP-ResNet1D-DS12"] = R2.apply_hp(cfg_ds, hp)
            arms.append(dict(model="SNGP_ResNet1D", cfg=CFG_BY_LABEL["SNGP-ResNet1D-DS12"],
                             seeds=NEW_SEEDS, tag=f"ds12_sngp_{R2.hp_key(hp)}",
                             label="SNGP-ResNet1D-DS12", protocol="inter-patient",
                             table="round2_ds12_runs"))
            kc = R2.kachuee_published_cfg(cfg_ds, len(ds.y_train))
            CFG_BY_LABEL["Kachuee2018-published-protocol-DS12"] = kc
            arms.append(dict(model="Kachuee2018", cfg=kc, seeds=NEW_SEEDS, tag="ds12_pubprot",
                             label="Kachuee2018-published-protocol-DS12",
                             protocol="inter-patient, published recipe", table="round2_ds12_runs"))
            ds_rows = R2.run_protocol(arms, ds, io, device, X_ood=X_ood, deadline=PART3_DEADLINE)
            print(R2.summarise(ds_rows, io, "round2_ds12_summary").to_string(index=False))
            print(R2.ds12_per_class(ds_rows, io).to_string(index=False))
            print(R2.intra_vs_inter(rows, ds_rows, io).to_string(index=False))
            print(R2.compare_arms(ds_rows, [("ECGNet-DS12", f"{m}-DS12") for m in ALL_ARCHS
                                            if m != "ECGNet"] + [("ECGNet-DS12", "SNGP-ResNet1D-DS12")],
                                  io, "round2_ds12_paired").to_string(index=False))
""")

md("""
## 37. Shift detection for the inter-patient models

The detector benchmark again, now with DS2 (unseen patients) as the in-distribution
reference and the DS1-trained checkpoints. External beat labels are four-class (Q removed).
""")
code("""
if RUN_PART3:
    with R2.section(io, "37_detectors_ds12") as sec:
        if ds is None or not ds_rows:
            sec.skipped("section 36 produced no inter-patient models")
        else:
            ext4 = {}
            if PTBXL_OK and X_ood is not None:
                ext4["PTB-XL"] = (X_ood, None, ood_record_ids)
            for _db, _bs in (beat_sets or {}).items():
                _k = _bs.y < 4
                ext4[_db] = (_bs.X[_k], _bs.y[_k], _bs.record[_k])
            if not ext4:
                sec.skipped("no external set available")
            else:
                cfg_ds = R2.ds12_cfg(cfg)
                plain = [dict(r, _cfg=CFG_BY_LABEL.get(r["label"], cfg_ds)) for r in ds_rows
                         if r["model"] != "SNGP_ResNet1D"]
                d37 = run_detector_benchmark(plain, ds, ext4, cfg_ds, io, device,
                                             test_records=ds.record_test, n_boot=1000,
                                             deadline=PART3_DEADLINE,
                                             table_prefix="round2_detector_benchmark_ds12")
                done_all = bool(d37.attrs.get("complete"))
                sn = [r for r in ds_rows if r["model"] == "SNGP_ResNet1D"]
                if sn:
                    R2.sngp_detection(sn, ds, ext4, CFG_BY_LABEL["SNGP-ResNet1D-DS12"], io, device,
                                      test_records=ds.record_test, n_boot=1000,
                                      table="round2_sngp_detection_ds12_raw")
                if not done_all:
                    sec.partial("detector sweep incomplete - re-run to resume")
""")

md("""
## 38. All-class beat-level accuracy on INCART and SVDB (R1.2, R3.3)

PTB-XL can only say whether the model *notices* a new domain. INCART and SVDB carry
beat-by-beat labels, so they also say whether it still *classifies correctly* there, for
every AAMI class, and whether its uncertainty flags the beats it gets wrong. Every
checkpoint - original, tuned, published, SNGP and inter-patient - is evaluated. The
pseudo-label table quantifies what broadcasting a record-level diagnosis to every beat would
have done.
""")
code("""
if RUN_PART3:
    with R2.section(io, "38_external_classification") as sec:
        if not beat_sets:
            sec.skipped("INCART / SVDB not available (section 27)")
        else:
            main_rows = [dict(r, label=r["model"]) for r in rows
                         if not r.get("variant") and r["model"] in R2.OUR_MODELS]
            new_rows = [r for r in intra_rows + sngp_rows + ds_rows if not r.get("reused")]
            todo = main_rows + new_rows
            ext_df = R2.external_classification(
                todo, lambda r: CFG_BY_LABEL.get(r["label"], cfg), beat_sets, io, device,
                mc_samples=cfg.uncertainty.mc_samples)
            print(R2.pseudo_label_error(beat_sets, io).to_string(index=False))
            if not ext_df.empty:
                print(ext_df.groupby(["external", "label"])[["macro_f1_NSVF", "accuracy", "Se_S",
                      "Se_V", "error_detection_auroc", "acc_at_cov90"]].mean().round(4).to_string())
            missing = {r["label"] for r in todo} - set(ext_df.get("label", []))
            if missing:
                sec.partial(f"no external results for {sorted(missing)[:5]}")
""")

md("""
# Part IV - RR intervals for unseen patients, and a preprocessing control

Section 36 showed that on unseen patients (DS2) the waveform-only models almost never
recognise supraventricular (S) beats: an S beat is defined mainly by arriving early, and a
single beat window carries no timing. Section 39 adds eight RR-interval features (previous
/ next interval, local and patient-average rhythm, and their ratios) to the strongest
backbone and to the published Kachuee model.

**Test-set discipline.** DS2 was already used in section 36, so the candidate designs are
fixed here in advance: waveform-only, +RR, +RR with focal loss, and Kachuee+RR. Their
hyper-parameters are chosen on DS1 validation, the reported "selected" model is the one with
the best mean DS1-validation macro-F1, and every candidate is reported on DS2 regardless.
Ten seeds per arm, so paired tests are not limited by sample size.

Section 41 asks whether part of the intra-patient shift detection in Parts II-III was really
detecting preprocessing (Kaggle-preprocessed beats vs this project's pipeline), by
comparing the same MIT-BIH patients processed both ways.
""")
code("""
import copy
from experiments import round3 as R3

PART4_BUDGET_HOURS = float(os.environ.get("ECG_PART4_HOURS", 3.0 if ON_KAGGLE else 48))
PART4_DEADLINE = time.time() + PART4_BUDGET_HOURS * 3600
RR_SEEDS = list(range(int(os.environ.get("ECG_RR_SEEDS", 10))))
# Same search budget as the waveform-only DS1/DS2 models (section 36), so "RR vs
# waveform" is not also "more tuning vs less tuning".
RR_HPO_TRIALS = int(os.environ.get("ECG_RR_HPO_TRIALS", os.environ.get("ECG_DS_HPO_TRIALS", 8)))
RUN_PART4 = os.environ.get("ECG_RUN_PART4", "1") != "0"
ds_w = ds_rr = rr_scaler = None
wave_rows, rr_rows, null_rows, rr_beat_sets, rr_det_sets = [], [], [], {}, {}
print(f"Part IV: {'ON' if RUN_PART4 else 'OFF'} | budget {PART4_BUDGET_HOURS} h | "
      f"seeds {RR_SEEDS} | RR search {RR_HPO_TRIALS} trials")
""")

md("""
## 39. RR-interval models on DS1/DS2 (inter-patient)

Same split, same beats and same labels as section 36 (checked beat for beat), plus RR
features scaled with statistics from the DS1 training records only. The waveform-only
ResNet1D and Kachuee arms from section 36 are extended from 5 to 10 seeds (the first 5 are
reused) so every comparison is seed-paired on 10 seeds.
""")
code("""
if RUN_PART4:
    with R2.section(io, "39_rr_ds12") as sec:
        ds_w, ds_rr, rr_scaler, rr_summ = R3.prepare_ds12_rr(
            cfg, io, DATA_ROOT, ANNOTATED_WORK_DIR, allow_download=ALLOW_ANNOTATED_DOWNLOAD)
        if ds_rr is None:
            sec.skipped(f"raw MIT-BIH not available: {rr_summ.get('source_status')}")
        else:
            cfg_ds, cfg_rr = R2.ds12_cfg(cfg), R3.rr_cfg(cfg)
            # External sets with RR (also gives the RR models a PTB-XL OOD set)
            _ptb = ({"paths": discovery["ptbxl_paths"], "verify": discovery["ptbxl"],
                     "seed": cfg.experiment.seeds[0], "X_ref": X_ood}
                    if PTBXL_OK and X_ood is not None else None)
            rr_beat_sets, rr_det_sets, rr_ext_report = R3.external_rr_sets(
                annotated if "annotated" in dir() else None, cfg, io, rr_scaler,
                MAX_BEATS_PER_RECORD, ptbxl=_ptb)
            X_ood_rr = rr_det_sets["PTB-XL"][0] if "PTB-XL" in rr_det_sets else None

            best_ds = R2.load_best_hp(io, "ds12")
            wave_arms = []
            for m in ("ResNet1D", "Kachuee2018"):
                if m in best_ds:
                    hp = best_ds[m]["hp"]
                    c = R2.apply_hp(cfg_ds, hp)
                    CFG_BY_LABEL[f"{m}-DS12"] = c
                    wave_arms.append(dict(model=m, cfg=c, seeds=RR_SEEDS, tag=f"ds12_{R2.hp_key(hp)}",
                                          label=f"{m}-DS12", protocol="inter-patient, waveform only",
                                          table="round3_ds12_wave_runs"))
            wave_rows = R2.run_protocol(wave_arms, ds_w, io, device, X_ood=X_ood,
                                        deadline=PART4_DEADLINE)

            best_rr = R2.hpo_search(["ResNet1D+RR", "Kachuee2018+RR"], ds_rr, cfg_rr, io, device,
                                    "ds12rr", n_trials=RR_HPO_TRIALS, epochs=HPO_EPOCHS,
                                    deadline=PART4_DEADLINE)
            hp = best_rr["ResNet1D+RR"]["hp"]
            c_rr = R2.apply_hp(cfg_rr, hp)
            c_focal = copy.deepcopy(c_rr)
            c_focal.training.loss, c_focal.training.focal_gamma = "focal", 2.0
            hp2 = best_rr["Kachuee2018+RR"]["hp"]
            c_k = R2.apply_hp(cfg_rr, hp2)
            CFG_BY_LABEL.update({"ResNet1D+RR-DS12": c_rr, "ResNet1D+RR+focal-DS12": c_focal,
                                 "Kachuee2018+RR-DS12": c_k})
            rr_arms = [
                dict(model="ResNet1D+RR", cfg=c_rr, seeds=RR_SEEDS, tag=f"ds12rr_{R2.hp_key(hp)}",
                     label="ResNet1D+RR-DS12", protocol="inter-patient + RR", table="round3_ds12_rr_runs"),
                dict(model="ResNet1D+RR", cfg=c_focal, seeds=RR_SEEDS,
                     tag=f"ds12rrfocal_{R2.hp_key(hp)}", label="ResNet1D+RR+focal-DS12",
                     protocol="inter-patient + RR, focal loss", table="round3_ds12_rr_runs"),
                dict(model="Kachuee2018+RR", cfg=c_k, seeds=RR_SEEDS, tag=f"ds12rr_{R2.hp_key(hp2)}",
                     label="Kachuee2018+RR-DS12", protocol="inter-patient + RR", table="round3_ds12_rr_runs")]
            # Clean ablations. (a) RR models with the waveform models' OWN hyper-parameters:
            # the difference to the waveform arm is then the RR information alone.
            for m in ("ResNet1D", "Kachuee2018"):
                if m in best_ds:
                    hpw = best_ds[m]["hp"]
                    cw = R2.apply_hp(cfg_rr, hpw)
                    CFG_BY_LABEL[f"{m}+RR(wave-hp)-DS12"] = cw
                    rr_arms.append(dict(model=f"{m}+RR", cfg=cw, seeds=RR_SEEDS,
                                        tag=f"ds12rrwhp_{R2.hp_key(hpw)}",
                                        label=f"{m}+RR(wave-hp)-DS12",
                                        protocol="inter-patient + RR, waveform hyper-parameters",
                                        table="round3_ds12_rr_runs"))
            rr_rows = R2.run_protocol(rr_arms, ds_rr, io, device, X_ood=X_ood_rr,
                                      deadline=PART4_DEADLINE)
            # (b) null control: the tuned RR architecture with the RR columns zeroed.
            CFG_BY_LABEL["ResNet1D+RR-null-DS12"] = c_rr
            null_rows = R2.run_protocol([dict(model="ResNet1D+RR", cfg=c_rr, seeds=RR_SEEDS,
                                              tag=f"ds12rrnull_{R2.hp_key(hp)}",
                                              label="ResNet1D+RR-null-DS12",
                                              protocol="CONTROL: RR inputs zeroed",
                                              table="round3_ds12_null_runs")],
                                        R3.null_rr(ds_rr), io, device, deadline=PART4_DEADLINE)

            all4 = wave_rows + rr_rows + null_rows
            print(R2.summarise(all4, io, "round3_ds12_summary").to_string(index=False))
            print(R2.ds12_per_class(all4, io, table="round3_ds12_per_class").to_string(index=False))
            sel = R3.select_by_validation(rr_rows, io)
            print("selected on DS1 validation:", sel.get("selected"), sel.get("val_macro_f1"))
            print(R2.compare_arms(all4, [
                ("ResNet1D+RR(wave-hp)-DS12", "ResNet1D-DS12"),        # RR information alone
                ("Kachuee2018+RR(wave-hp)-DS12", "Kachuee2018-DS12"),  # RR information alone
                ("ResNet1D+RR-DS12", "ResNet1D+RR-null-DS12"),         # RR vs same model, RR zeroed
                ("ResNet1D+RR-DS12", "ResNet1D-DS12"),                 # total (RR + its own tuning)
                ("Kachuee2018+RR-DS12", "Kachuee2018-DS12"),
                ("ResNet1D+RR+focal-DS12", "ResNet1D+RR-DS12"),        # focal loss
                ("ResNet1D+RR-DS12", "Kachuee2018+RR-DS12")],
                io, "round3_ds12_paired").to_string(index=False))
""")

md("""
## 40. RR models under dataset shift: INCART, SVDB, PTB-XL

The RR models go through the same two analyses as every other model: shift detection
against each external set (DS2 as the in-distribution reference) and all-class beat-level
accuracy on INCART and SVDB. RR for INCART/SVDB comes from the reference beat positions,
for PTB-XL from detected R peaks. Heart rate differs between datasets, so this also shows
whether RR features change how visible the shift is.
""")
code("""
if RUN_PART4:
    with R2.section(io, "40_rr_shift_external") as sec:
        if not rr_rows:
            sec.skipped("section 39 produced no RR models")
        elif not rr_det_sets:
            sec.skipped("no external set with RR available")
        else:
            cfg_rr = R3.rr_cfg(cfg)
            d40 = run_detector_benchmark(
                [dict(r, _cfg=CFG_BY_LABEL[r["label"]]) for r in rr_rows], ds_rr, rr_det_sets,
                cfg_rr, io, device, test_records=ds_rr.record_test, n_boot=1000,
                deadline=PART4_DEADLINE, table_prefix="round3_detector_benchmark_rr")
            # waveform reference arms: their new seeds join the section-37 table
            ext4 = {}
            if PTBXL_OK and X_ood is not None:
                ext4["PTB-XL"] = (X_ood, None, ood_record_ids)
            for _db, _bs in (beat_sets or {}).items():
                _k = _bs.y < 4
                ext4[_db] = (_bs.X[_k], _bs.y[_k], _bs.record[_k])
            d40w = run_detector_benchmark(
                [dict(r, _cfg=CFG_BY_LABEL[r["label"]]) for r in wave_rows], ds_w, ext4,
                R2.ds12_cfg(cfg), io, device, test_records=ds_w.record_test, n_boot=1000,
                deadline=PART4_DEADLINE, table_prefix="round2_detector_benchmark_ds12")
            print(d40.groupby(["external", "detector"])[["auroc_all", "auroc_stratified"]]
                  .mean().round(3).to_string())
            ec = R2.external_classification(rr_rows, lambda r: CFG_BY_LABEL[r["label"]],
                                            rr_beat_sets, io, device,
                                            mc_samples=cfg.uncertainty.mc_samples,
                                            table="round3_external_classification")
            if beat_sets:
                ec = R2.external_classification(wave_rows, lambda r: CFG_BY_LABEL[r["label"]],
                                                beat_sets, io, device,
                                                mc_samples=cfg.uncertainty.mc_samples,
                                                table="round3_external_classification")
            if not ec.empty:
                print(ec.groupby(["external", "label"])[["macro_f1_NSVF", "Se_S", "PPV_S", "Se_V",
                      "error_detection_auroc"]].mean().round(3).to_string())
            if not (d40.attrs.get("complete") and d40w.attrs.get("complete")):
                sec.partial("detector sweep incomplete - re-run to resume")
""")

md("""
## 41. Control: is intra-patient shift detection partly preprocessing?

The Kaggle MIT-BIH beats were preprocessed by the dataset's authors; every external beat
went through this project's pipeline. Here the external set is the **same MIT-BIH
recordings** (all 44 DS1+DS2 records) passed through this project's pipeline, and the
reference is the Kaggle test set, exactly as in section 26. Same patients, same database:
detection AUROC near 0.5 means the Part II-III detectors respond to new data, not to
preprocessing; AUROC well above 0.5 means part of their apparent shift detection is
preprocessing, and the intra-patient detection numbers must be read with that caveat.
""")
code("""
if RUN_PART4:
    with R2.section(io, "41_preprocessing_control") as sec:
        main_rows = [dict(r, label=r["model"]) for r in rows
                     if not r.get("variant") and r["model"] in R2.OUR_MODELS]
        pc = R3.preprocessing_control(main_rows, data, cfg, io, device, deadline=PART4_DEADLINE)
        if pc["status"] == "SKIPPED":
            sec.skipped(pc["reason"])
        else:
            print(f"{pc['n_beats']} beats from {pc['n_records']} records")
            print(pc["detectors"].groupby("detector")[["auroc_all"]].mean().round(3)
                  .sort_values("auroc_all", ascending=False).to_string())
            print(pc["distance"].round(3).to_string(index=False))
            if pc["status"] == "PARTIAL":
                sec.partial("detector sweep incomplete - re-run to resume")
""")

md("""
## 31. Reviewer coverage report

Checks which result files exist and whether each sweep finished, and writes
`REVIEWER_COVERAGE.md` next to the results. It reports what the files show; it does not
judge whether the manuscript text answers a point.
""")
code("""
from experiments.coverage import write_coverage
coverage_md = write_coverage(io, OUTPUT_ROOT)
print(coverage_md)
""")

md("## 23. Results export")
code("""
import shutil, json
manifest = {
    "environment": env,
    "config": json.loads(json.dumps(dict(cfg), default=str)),
    "dataset_discovery": discovery,
    "data_summary": summary,
    "ptbxl_ood_summary": ood_summary,
    "imbalance_selection": imb_sel,
    "main_experiment_id": main_result["experiment_id"],
    "aggregated_models": agg_models,
    "aggregated_ablation": agg_ablation,
    "statistics": stats_out,
    "rejection_hypothesis": rej_test,
    "ood_class_matched_sweep": ood_sweep,
    "ablation_paired_tests": abl_stats,
    "leakage_audit": audit,
    "revision_classical_baselines": classical_rows,
    "revision_detector_benchmark": (None if detector_df is None or detector_df.empty
                                    else detector_df.to_dict("records")),
    "revision_annotated_datasets": annotated_report,
    "annotated_sources": {k: v.to_dict() for k, v in annotated["sources"].items()}
                         if "annotated" in dir() else None,
    "revision_detector_benchmark_annotated": (None if detector_df_annotated is None
                                              or detector_df_annotated.empty
                                              else detector_df_annotated.to_dict("records")),
    "revision_compute_cost": cost_rows,
    "revision_train_val_test": tvt["summary"],
    "revision_familiarity": fam_df,
    "round2_sections": R2.section_status(io) if "R2" in dir() else None,
}
io.save_json(manifest, "logs", "run_manifest.json")       # _jsonify handles DataFrames
_zip = shutil.make_archive(str(WORK_ROOT / "ecg_results"), "zip", io.results)
print("results archived ->", _zip)
""")

md("## 24. Checkpoint summary")
code("""
for p in sorted(io.checkpoints.glob("*.best.pt")):
    print(f"{p.name:<52} {p.stat().st_size/1e6:6.2f} MB")
print(f"\\ntotal experiments completed: {len(list(io.path('logs','.').glob('*_result.json')))}")
print(f"\\nLaunch the demo with:\\n"
      f"  python app/gradio_app.py \\\\\\n"
      f"    --checkpoint {io.checkpoint_path(main_result['experiment_id']).with_suffix('.best.pt')} \\\\\\n"
      f"    --result {io.path('logs', main_result['experiment_id'] + '_result.json')}")
""")

md("""
## What to write up

Fill `paper/manuscript.md` from `results/logs/run_manifest.json` and the CSV tables.
Every placeholder in the manuscript maps to a specific artifact; if an artifact is
missing, the claim comes out of the paper rather than being estimated.

If the proposed model does not beat the baselines, or PTB-XL uncertainty is not higher,
or rejection does not improve reliability - report it. A clean negative result on
cross-dataset uncertainty is a more useful contribution than a forced positive one.
""")

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
    },
    "nbformat": 4, "nbformat_minor": 5,
}

# Every code cell must parse. A stray "\n" inside one of the triple-quoted blocks
# above becomes a real newline and splits a string literal; that produced a
# SyntaxError at runtime once, so the builder now refuses to emit a broken notebook.
import ast as _ast
_bad = []
for _i, _c in enumerate(CELLS):
    if _c["cell_type"] != "code":
        continue
    _body = "\n".join(l for l in "".join(_c["source"]).splitlines()
                       if not l.lstrip().startswith("!"))
    try:
        _ast.parse(_body)
    except SyntaxError as _e:
        _bad.append((_i, _e))
if _bad:
    for _i, _e in _bad:
        print(f"cell {_i}: {_e}")
    raise SystemExit(f"refusing to write: {len(_bad)} code cell(s) do not parse")

out = Path(__file__).parent / "ecg_master_notebook.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out} ({len(CELLS)} cells, all code cells parse)")
