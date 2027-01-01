"""Patient-level (record-level) uncertainty for classification results (Reviewer 1, comment 5).

Statistical unit: the RECORD (one patient in MIT-BIH, INCART and SVDB). For a set of runs
of one model (different seeds, same test set) the two-level bootstrap resamples test
records with replacement; for each resample it recomputes the metric for every seed
and averages over seeds. The 2.5/97.5 percentiles give a 95 % CI that reflects
patient-to-patient variation, with seed variation averaged in. A paired version
resamples the SAME records for two models and gives a CI and a two-sided bootstrap
p-value for their difference.

Fast: each run is reduced to one 4x4 confusion matrix per record, so a resample is a sum
of matrices.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

METRICS = ("macro_f1", "accuracy", "Se_S", "PPV_S", "Se_V", "PPV_V", "Se_F", "PPV_F", "Se_N")


def per_record_confusions(y, pred, rec, records: Sequence[str], k: int = 4) -> np.ndarray:
    """[n_records, k, k] confusion matrices (rows = true class)."""
    out = np.zeros((len(records), k, k), dtype=np.int64)
    pos = {r: i for i, r in enumerate(records)}
    ri = np.array([pos[r] for r in rec])
    ok = (y < k) & (pred < k)
    np.add.at(out, (ri[ok], y[ok], pred[ok]), 1)
    return out


def metrics_from_confusion(C: np.ndarray) -> Dict[str, float]:
    tp = np.diag(C).astype(float)
    se = np.divide(tp, C.sum(1), out=np.zeros_like(tp), where=C.sum(1) > 0)
    ppv = np.divide(tp, C.sum(0), out=np.zeros_like(tp), where=C.sum(0) > 0)
    f1 = np.divide(2 * se * ppv, se + ppv, out=np.zeros_like(tp), where=(se + ppv) > 0)
    d = {"macro_f1": float(f1.mean()), "accuracy": float(tp.sum() / max(C.sum(), 1))}
    for i, c in enumerate("NSVF"):
        d[f"Se_{c}"], d[f"PPV_{c}"] = float(se[i]), float(ppv[i])
    return d


def _stack(runs: List[Dict], records: Sequence[str]) -> np.ndarray:
    """runs: [{'y','pred','rec'}] for one model (one per seed) -> [n_seeds, n_rec, 4, 4]."""
    return np.stack([per_record_confusions(r["y"], r["pred"], r["rec"], records) for r in runs])


def record_bootstrap(runs: List[Dict], n_boot: int = 2000, seed: int = 0,
                     metrics: Sequence[str] = METRICS) -> Dict:
    records = sorted(set(np.concatenate([r["rec"] for r in runs]).tolist()))
    C = _stack(runs, records)
    rng = np.random.default_rng(seed)
    point = {m: float(np.mean([metrics_from_confusion(c.sum(0))[m] for c in C])) for m in metrics}
    boots = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(records), len(records))
        vals = [metrics_from_confusion(c[idx].sum(0)) for c in C]
        for m in metrics:
            boots[m].append(np.mean([v[m] for v in vals]))
    out = {"n_records": len(records), "n_seeds": len(runs), "n_boot": n_boot,
           "unit": "record (patient); seeds averaged within each resample"}
    for m in metrics:
        b = np.asarray(boots[m])
        out[m] = {"point": point[m], "ci_low": float(np.percentile(b, 2.5)),
                  "ci_high": float(np.percentile(b, 97.5))}
    return out


def paired_record_bootstrap(runs_a: List[Dict], runs_b: List[Dict], n_boot: int = 2000,
                            seed: int = 0, metric: str = "macro_f1") -> Dict:
    """A minus B on the same test records. Seeds need not be paired here: each model's
    seed-mean is taken within every record resample."""
    records = sorted(set(np.concatenate([r["rec"] for r in runs_a + runs_b]).tolist()))
    A, B = _stack(runs_a, records), _stack(runs_b, records)
    rng = np.random.default_rng(seed)

    def mean_metric(S, idx):
        return np.mean([metrics_from_confusion(c[idx].sum(0))[metric] for c in S])

    full = np.arange(len(records))
    point = mean_metric(A, full) - mean_metric(B, full)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(records), len(records))
        diffs[b] = mean_metric(A, idx) - mean_metric(B, idx)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"metric": metric, "difference": float(point),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "p_bootstrap": float(min(1.0, max(p, 1.0 / n_boot))),
            "n_records": len(records), "n_seeds_a": len(runs_a), "n_seeds_b": len(runs_b),
            "unit": "record (patient)"}


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()
