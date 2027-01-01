"""Statistics against direct, small-scale reference calculations (never vacuous)."""
import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from ecg_r2.bootstrap import (AurocDesign, ClassificationBootstrap, ClusterIndex, align_runs,
                              draw_indices, holm, pair_counts, percentile_ci, shifted_null_p,
                              weights_from_indices)
from ecg_r2.metrics import (auroc, confusion, ece, macro_f1, macro_f1_r1, per_class_from_confusion,
                            summary_from_confusion)


def _data(seed=0, n0=400, n1=300, k0=6, k1=5):
    rng = np.random.default_rng(seed)
    neg, pos = rng.normal(size=n0), rng.normal(0.6, 1.2, size=n1)
    cn = np.array([f"r{i}" for i in rng.integers(0, k0, n0)])
    cp = np.array([f"e{i}" for i in rng.integers(0, k1, n1)])
    return neg, pos, cn, cp


def test_pair_count_auroc_equals_sklearn_and_ties():
    neg, pos, cn, cp = _data()
    a = ClusterIndex.of(cn); b = ClusterIndex.of(cp)
    U = pair_counts(neg, a.inv, a.k, pos, b.inv, b.k)
    want = roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])
    assert np.isclose(U.sum() / (len(neg) * len(pos)), want)
    assert np.isclose(auroc(neg, pos), want)
    # transposed loop branch (more neg clusters than pos clusters) gives the same counts
    U2 = pair_counts(neg, a.inv, a.k, pos, np.zeros(len(pos), int), 1)
    assert np.isclose(U2.sum(), U.sum())
    # ties: identical scores -> 0.5
    t = np.ones(50)
    assert auroc(t, t) == 0.5
    tn, tp = np.array([0, 1, 1, 2]), np.array([1, 1, 2, 3])
    assert np.isclose(auroc(tn, tp), roc_auc_score([0] * 4 + [1] * 4, np.r_[tn, tp]))


def test_replicates_equal_naive_resampled_concatenation_with_multiplicities():
    neg, pos, cn, cp = _data(1)
    des = AurocDesign(cn, cp, joint=False, n_boot=30, seed=5)
    _, reps = des.replicates(neg, pos)
    for b in range(30):
        wn, wp = des.Wn[b], des.Wp[b]
        idx_n = np.concatenate([np.repeat(np.flatnonzero(des.cn.inv == k), int(wn[k])) for k in range(des.cn.k)])
        idx_p = np.concatenate([np.repeat(np.flatnonzero(des.cp.inv == k), int(wp[k])) for k in range(des.cp.k)])
        ref = roc_auc_score(np.r_[np.zeros(len(idx_n)), np.ones(len(idx_p))], np.r_[neg[idx_n], pos[idx_p]])
        assert np.isclose(reps[b], ref)
    assert (des.Wn.sum(1) == des.cn.k).all() and (des.Wn.max() >= 2)   # multiplicities kept


def test_joint_resampling_uses_the_same_clusters_on_both_sides():
    rng = np.random.default_rng(2)
    clusters = np.array([f"p{i}" for i in rng.integers(0, 7, 500)])
    des = AurocDesign(clusters, clusters, joint=True, n_boot=50, seed=1)
    assert np.array_equal(des.Wn, des.Wp)
    ind = AurocDesign(clusters, clusters, joint=False, n_boot=50, seed=1)
    assert not np.array_equal(ind.Wn, ind.Wp)


def test_mean_auroc_ci_is_percentile_of_replicate_means_not_averaged_endpoints():
    neg, pos, cn, cp = _data(3)
    rng = np.random.default_rng(4)
    seeds_neg = [neg + rng.normal(0, s, len(neg)) for s in (0.1, 0.8, 1.5)]
    seeds_pos = [pos + rng.normal(0, s, len(pos)) for s in (0.1, 0.8, 1.5)]
    des = AurocDesign(cn, cp, joint=False, n_boot=400, seed=9, n_seeds=3)
    out = des.mean_over_seeds(seeds_neg, seeds_pos)
    per = np.vstack([des.replicates(a, b)[1] for a, b in zip(seeds_neg, seeds_pos)])
    lo, hi = np.percentile(per.mean(0), [2.5, 97.5])
    assert np.isclose(out["ci_low"], lo) and np.isclose(out["ci_high"], hi)
    avg_lo = np.mean([np.percentile(p, 2.5) for p in per])
    avg_hi = np.mean([np.percentile(p, 97.5) for p in per])
    assert not (np.isclose(out["ci_low"], avg_lo) and np.isclose(out["ci_high"], avg_hi))
    assert np.isclose(out["auroc"], np.mean([roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
                                             for a, b in zip(seeds_neg, seeds_pos)]))
    assert out["ci_hier_low"] <= out["ci_hier_high"]


def test_paired_detector_difference_shares_replicates():
    neg, pos, cn, cp = _data(5)
    des = AurocDesign(cn, cp, joint=False, n_boot=300, seed=2, n_seeds=1)
    d = des.paired_difference([neg], [pos], [neg], [pos])
    assert d["difference"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0
    d2 = des.paired_difference([neg], [pos + 2], [neg], [pos])
    assert d2["difference"] > 0.2 and d2["p_value"] < 0.05


def _runs(seed, n=600, k=8, acc=0.8, S=3):
    rng = np.random.default_rng(seed)
    y = rng.choice(4, n, p=[0.7, 0.12, 0.13, 0.05])
    cl = np.array([f"c{i}" for i in rng.integers(0, k, n)])
    runs = []
    for s in range(S):
        pred = np.where(rng.random(n) < acc, y, rng.integers(0, 4, n))
        runs.append({"y": y, "pred": pred, "cluster": cl, "beat_id": np.array([f"b{i}" for i in range(n)])})
    return runs


def test_classification_bootstrap_matches_naive_recomputation():
    runs = _runs(0)
    cb = ClassificationBootstrap(runs[0]["cluster"], 40, 3)
    out = cb.evaluate(runs, keep_reps=True)
    assert np.isclose(out["macro_f1"], np.mean([f1_score(r["y"], r["pred"], average="macro") for r in runs]))
    for b in range(40):
        idx = np.concatenate([np.flatnonzero(cb.ci.inv == c) for c in cb.idx[b]])
        f = np.mean([macro_f1(confusion(r["y"][idx], r["pred"][idx])) for r in runs])
        assert np.isclose(out["_reps"]["macro_f1"][b], f)
    assert out["n_clusters"] == 8 and out["n_boot"] == 40
    pooled = confusion(np.concatenate([r["y"] for r in runs]), np.concatenate([r["pred"] for r in runs]))
    assert np.isclose(out["macro_f1_pooled_seeds"], macro_f1(pooled))


def test_paired_bootstrap_same_indices_and_null_shift_p():
    a, b = _runs(1, acc=0.9), _runs(1, acc=0.9)
    cb = ClassificationBootstrap(a[0]["cluster"], 300, 1)
    same = cb.paired(a, a)
    assert same["difference"] == 0 and same["ci_low"] == 0 and same["p_value"] == 1.0
    worse = _runs(1, acc=0.5)
    d = cb.paired(a, worse)
    assert d["difference"] > 0.1 and d["p_value"] < 0.01
    boot = np.array([0.1, 0.2, 0.3, -0.05, 0.25])
    assert np.isclose(shifted_null_p(0.2, boot), (1 + np.sum(np.abs(boot - 0.2) >= 0.2)) / 6)


def test_missing_class_convention_and_replicate_counts():
    C = np.array([[50, 0, 0, 0], [0, 5, 0, 0], [0, 0, 7, 0], [0, 0, 0, 0]])   # no F at all
    pc = per_class_from_confusion(C)
    assert np.isnan(pc["f1"][3]) and np.isclose(macro_f1(C), 1.0) and np.isclose(macro_f1_r1(C), 0.75)
    C2 = C.copy(); C2[0, 3] = 2                                                 # F predicted, absent
    assert per_class_from_confusion(C2)["f1"][3] == 0.0
    rng = np.random.default_rng(0)
    y = np.zeros(200, int); y[:3] = 3                                           # F only in cluster c0
    cl = np.array(["c0"] * 10 + [f"c{i}" for i in rng.integers(1, 10, 190)])
    runs = [{"y": y, "pred": y.copy(), "cluster": cl}]
    out = ClassificationBootstrap(cl, 500, 2).evaluate(runs)
    assert out["reps_missing_F"] > 0 and out["reps_missing_N"] == 0
    assert out["Se_F_n_valid"] == 500 - out["reps_missing_F"]


def test_holm_against_reference_values():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted 0.005,0.01,0.03,0.04 -> 0.02, 0.03, 0.06, 0.06 (monotone)
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm([0.5, np.nan, 0.01]), [0.5, np.nan, 0.02], equal_nan=True)
    assert holm([0.9, 0.8]) == [1.0, 1.0]          # 0.8 x 2 capped at 1; monotone


def test_align_runs_by_identity_never_by_position():
    runs = _runs(2, S=2)
    r0 = runs[0]
    perm = np.random.default_rng(0).permutation(len(r0["y"]))
    shuffled = {k: v[perm] for k, v in r0.items()}
    al = align_runs([r0, shuffled], r0["beat_id"])
    assert np.array_equal(al[1]["pred"], r0["pred"])
    with pytest.raises(ValueError):
        align_runs([r0, {k: v[:-1] for k, v in r0.items()}], r0["beat_id"])      # missing beat
    bad = dict(r0); bad["y"] = (r0["y"] + 1) % 4
    with pytest.raises(ValueError):
        align_runs([r0, bad], r0["beat_id"])                                      # labels differ
    dup = dict(r0); dup["beat_id"] = r0["beat_id"].copy(); dup["beat_id"][1] = dup["beat_id"][0]
    with pytest.raises(ValueError):
        align_runs([dup], r0["beat_id"])


def test_ece_and_balanced_accuracy():
    p = np.array([[0.9, 0.1, 0, 0], [0.6, 0.4, 0, 0], [0.2, 0.8, 0, 0], [0.3, 0.7, 0, 0]])
    y = np.array([0, 1, 1, 1])
    # bins: 0.9 (correct), 0.6 (wrong), 0.8 (correct), 0.7 (correct)
    want = (abs(1 - 0.9) + abs(0 - 0.6) + abs(1 - 0.8) + abs(1 - 0.7)) / 4
    assert np.isclose(ece(p, y), want)
    s = summary_from_confusion(confusion(y, p.argmax(1)))
    assert np.isclose(s["balanced_accuracy"], (1 / 1 + 2 / 3) / 2)


def test_percentile_ci_ignores_invalid_replicates():
    lo, hi, n = percentile_ci(np.array([np.nan, 0.1, 0.2, 0.3, np.inf]))
    assert n == 3 and lo >= 0.1 and hi <= 0.3
