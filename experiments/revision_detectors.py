"""E3: shift-detector benchmark across uncertainty families, from EXISTING checkpoints.

No retraining. For every architecture and seed already trained, computes the
detection AUROC (all beats, class-matched, class-stratified) and a record-level
bootstrap CI for each detector family, plus a seed-group deep ensemble.

Kaggle usage (after the main notebook has run):
    from experiments.revision_detectors import run_detector_benchmark
    out = run_detector_benchmark(rows, data, external_sets, cfg, io, device)

`external_sets` maps a name to (X, y_or_None, record_ids). Pass y=None for
PTB-XL (unlabelled); pass real beat labels for INCART / SVDB.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.models.architectures import build_model
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.uncertainty.shift_detectors import (GDADensityDetector, KNNDetector, LastLayerLaplace,
                                             MahalanobisDetector, energy_score, ensemble_scores,
                                             entropy, extract_features, msp_score)
from src.uncertainty.stratified_auroc import (cluster_bootstrap_auroc, mixture_decomposition,
                                              pairwise_auroc)

RAW_COLUMNS = ["model", "seed", "external", "detector", "auroc_all", "auroc_ci_low",
               "auroc_ci_high", "auroc_normal_only", "auroc_stratified",
               "composition_bias", "external_labels"]

FEATURE_DETECTORS = {
    "mahalanobis": lambda: MahalanobisDetector(),
    "knn": lambda: KNNDetector(k=50),
    "gda_density": lambda: GDADensityDetector(),
}


def _load(exp_id: str, model_name: str, cfg, io, device):
    m = build_model(model_name, cfg).to(device)
    ck = torch.load(io.checkpoint_path(exp_id).with_suffix(".best.pt"), map_location=device,
                    weights_only=False)
    m.load_state_dict(ck.get("model_state", ck))
    return m.eval()


def _scores_for_model(m, data, X, cfg, device, fitted, la) -> Dict[str, np.ndarray]:
    f = extract_features(m, X, device)
    s = {"msp": msp_score(f["logits"]), "energy": energy_score(f["logits"]),
         "softmax_entropy": entropy(torch.softmax(torch.tensor(f["logits"]), 1).numpy())}
    mc = mc_dropout_predict(m, X, device, cfg.uncertainty.mc_samples, cfg.training.eval_batch_size)
    s["mc_entropy"], s["mc_mutual_info"] = mc["predictive_entropy"], mc["mutual_information"]
    for name, det in fitted.items():
        s[name] = det.score(f["features"])
    s["laplace_entropy"] = entropy(la.predict(f["features"]))
    s["_pred"] = f["logits"].argmax(1)
    return s


DEFAULT_PREFIX = "revision_detector_benchmark"


def _partial_path(io, prefix: str = DEFAULT_PREFIX):
    return io.path("tables", f"{prefix}_raw.csv")


def load_partial(io, prefix: str = DEFAULT_PREFIX) -> pd.DataFrame:
    """Rows already scored in an earlier session, if any."""
    p = _partial_path(io, prefix)
    if not p.exists():
        return pd.DataFrame(columns=RAW_COLUMNS)
    try:
        return pd.read_csv(p)
    except Exception:  # noqa: BLE001 - a half-written CSV is simply discarded
        return pd.DataFrame(columns=RAW_COLUMNS)


def _flush(out, io, prefix: str = DEFAULT_PREFIX):
    """Persist every row scored so far. Called after each checkpoint finishes, so an
    interruption costs at most the checkpoint in flight."""
    df = pd.DataFrame(out, columns=RAW_COLUMNS)
    df.to_csv(_partial_path(io, prefix), index=False)
    return df


def run_detector_benchmark(rows, data, external_sets: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]],
                           cfg, io, device, test_records: Optional[np.ndarray] = None,
                           n_boot: int = 1000, ensemble_size: int = 5,
                           deadline: Optional[float] = None,
                           resume: bool = True,
                           table_prefix: str = DEFAULT_PREFIX) -> pd.DataFrame:
    """Score every trained checkpoint with every detector family. Inference only.

    rows      : output of run_multiseed; ablation variants and the SVM are skipped.
    deadline  : time.time() value. Checked BEFORE each checkpoint, so a checkpoint that
                has started always finishes and is saved. Passing an already-expired
                deadline scores nothing; it never raises.
    resume    : reuse rows already in revision_detector_benchmark_raw.csv and score only
                the (model, seed, external) combinations missing from it.

    Returns a DataFrame with RAW_COLUMNS. If nothing could be scored the frame is empty
    but still carries those columns, so a caller may group it without a KeyError. An
    empty or partial result never overwrites a previously complete summary.
    """
    import time
    if test_records is None:                 # Kaggle mirror has no record ids: each beat its own cluster
        test_records = np.arange(len(data.y_test))

    work = [r for r in rows if not r.get("variant") and r["model"] != "SVM"
            and not str(r["model"]).startswith("SNGP")]
    # `label` distinguishes checkpoints of the same architecture trained under a different
    # protocol (tuned hyper-parameters, DS1/DS2 inter-patient). It is what the table and the
    # resume keys use; `model` is still what gets built.
    lab = lambda r: str(r.get("label") or r["model"])  # noqa: E731
    classes = range(int(cfg.data.num_classes))
    prior = load_partial(io, table_prefix) if resume else pd.DataFrame(columns=RAW_COLUMNS)
    out = prior.to_dict("records")
    done_keys = {(str(r["model"]), str(r["seed"]), str(r["external"])) for r in out}
    wanted = set(external_sets)
    if prior.shape[0]:
        print(f"resuming: {len(prior)} row(s) already on disk")

    ens_cache, scored, skipped_budget = {}, [], 0
    for r in work:
        need = [e for e in wanted
                if (lab(r), str(r["seed"]), e) not in done_keys]
        if not need:
            continue
        if deadline is not None and time.time() > deadline:
            skipped_budget += 1
            continue
        try:
            # A row may carry the config it was trained with (tuned dropout rate, 4-class
            # inter-patient head); MC-dropout must use that model's own dropout rate.
            m = _load(r["experiment_id"], r["model"], r.get("_cfg") or cfg, io, device)
        except FileNotFoundError:
            print(f"  no checkpoint for {r['experiment_id']} - skipped")
            continue
        scored.append(r["experiment_id"])

        tr = extract_features(m, data.X_train, device)
        fitted = {k: f().fit(tr["features"], data.y_train) for k, f in FEATURE_DETECTORS.items()}
        la = LastLayerLaplace(m.fc).fit_ggn(tr["features"])
        la.tune_prior(extract_features(m, data.X_val, device)["features"], data.y_val)

        src = _scores_for_model(m, data, data.X_test, cfg, device, fitted, la)
        probs_src = torch.softmax(torch.tensor(extract_features(m, data.X_test, device)["logits"]), 1).numpy()
        ens_cache.setdefault(lab(r), {})[r["seed"]] = {"src": probs_src}
        for ext_name in need:
            X_e, y_e, rec_e = external_sets[ext_name]
            ext = _scores_for_model(m, data, X_e, cfg, device, fitted, la)
            ens_cache[lab(r)][r["seed"]][ext_name] = torch.softmax(
                torch.tensor(extract_features(m, X_e, device)["logits"]), 1).numpy()
            labels_e = y_e if y_e is not None else ext["_pred"]   # proxy only for PTB-XL
            for det in [k for k in src if not k.startswith("_")]:
                dec = mixture_decomposition(src[det], data.y_test, ext[det], labels_e, classes)
                cb = cluster_bootstrap_auroc(src[det], test_records, ext[det], rec_e, n_boot=n_boot)
                out.append({"model": lab(r), "seed": r["seed"], "external": ext_name,
                            "detector": det, "auroc_all": dec["auroc_direct"],
                            "auroc_ci_low": cb["ci_low"], "auroc_ci_high": cb["ci_high"],
                            "auroc_normal_only": dec["class_matched"].get(0),
                            "auroc_stratified": dec["auroc_stratified"],
                            "composition_bias": dec["composition_bias"],
                            "external_labels": "beat annotations" if y_e is not None
                            else "PREDICTED (proxy, not ground truth)"})
        _flush(out, io, table_prefix)        # checkpoint finished -> its rows are on disk
        print(f"  scored {r['experiment_id']} ({len(out)} rows on disk)")

    # Deep ensembles from disjoint seed groups (no retraining, no extra budget).
    for model, by_seed in ens_cache.items():
        seeds = sorted(by_seed)
        for g, start_i in enumerate(range(0, len(seeds) - ensemble_size + 1, ensemble_size)):
            grp = seeds[start_i:start_i + ensemble_size]
            e_src = ensemble_scores([by_seed[s]["src"] for s in grp])
            for ext_name in external_sets:
                if not all(ext_name in by_seed[s] for s in grp):
                    continue
                X_e, y_e, rec_e = external_sets[ext_name]
                e_ext = ensemble_scores([by_seed[s][ext_name] for s in grp])
                labels_e = y_e if y_e is not None else e_ext["predictions"]
                for det in ("predictive_entropy", "mutual_information"):
                    dec = mixture_decomposition(e_src[det], data.y_test, e_ext[det], labels_e, classes)
                    out.append({"model": model, "seed": f"ensemble_group{g}", "external": ext_name,
                                "detector": f"ensemble_{det}", "auroc_all": dec["auroc_direct"],
                                "auroc_normal_only": dec["class_matched"].get(0),
                                "auroc_stratified": dec["auroc_stratified"],
                                "composition_bias": dec["composition_bias"],
                                # Same provenance flag as the single-model rows: a reader of
                                # the CSV must be able to tell proxy labels from real ones.
                                "external_labels": "beat annotations" if y_e is not None
                                else "PREDICTED (proxy, not ground truth)"})
    if ens_cache:
        _flush(out, io, table_prefix)

    df = pd.DataFrame(out, columns=RAW_COLUMNS)
    if skipped_budget:
        print(f"*** time budget reached: {skipped_budget} checkpoint(s) not started. "
              f"Re-run with a larger PART2_BUDGET_HOURS; finished rows are on disk. ***")
    if df.empty:
        print("detector benchmark produced no rows - nothing was scored. Raise the Part II "
              "budget, or check that checkpoints exist. No summary was written.")
        return df

    expected = {(lab(r), str(r["seed"]), e) for r in work for e in wanted}
    have = {(str(r["model"]), str(r["seed"]), str(r["external"])) for r in out}
    df.attrs["models_scored"] = sorted(set(scored))
    df.attrs["complete"] = expected <= have
    df.to_csv(_partial_path(io, table_prefix), index=False)

    if df.attrs["complete"]:
        summ = (df.groupby(["external", "model", "detector"])
                  [["auroc_all", "auroc_normal_only", "auroc_stratified"]]
                  .agg(["mean", "std"]).round(4))
        summ.to_csv(io.path("tables", f"{table_prefix}_summary.csv"))
    else:
        # A summary over part of the sweep would be read as the whole sweep. Write it
        # under a name that cannot be mistaken for the final table instead.
        missing = len(expected - have)
        summ = (df.groupby(["external", "model", "detector"])
                  [["auroc_all", "auroc_normal_only", "auroc_stratified"]]
                  .agg(["mean", "std"]).round(4))
        summ.to_csv(io.path("tables", f"{table_prefix}_summary_PARTIAL.csv"))
        print(f"PARTIAL: {len(have)}/{len(expected)} combinations scored "
              f"({missing} missing). Summary written as ..._summary_PARTIAL.csv; the final "
              f"summary is NOT written until the sweep completes.")
    return df
