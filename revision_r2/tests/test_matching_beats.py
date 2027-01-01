"""One-to-one matching, canonical beat ids, detector timing, context boundaries, segments."""
import numpy as np
import pytest

from ecg_r2.matching import match_peaks, r1_nearest_match


def test_one_to_one_and_r1_reuse():
    a = np.array([100, 200, 300])
    d = np.array([95, 104, 300])                       # two detections near annotation 0
    r = match_peaks(a, d, 18)
    assert r.n_matched == 2
    assert len(set(r.ann_idx.tolist())) == len(r.ann_idx) == len(set(r.det_idx.tolist()))
    assert r.det_idx[0] == 1                           # the closer detection (|104-100| = 4 < 5)
    r1 = r1_nearest_match(a, d, 18)
    assert list(r1["ann_idx"]) == [0, 0, 2]            # R1 reused annotation 0
    assert r.conflicts["r1_rule_reused_annotations"] == 1
    assert r.unmatched_det().tolist() == [0] and r.unmatched_ann().tolist() == [1]


def test_maximum_cardinality_where_greedy_nearest_fails():
    # det 0 is nearest to ann 1 but only det 0 can serve ann 0; optimal: (0,0), (1,1)
    a = np.array([100, 115])
    d = np.array([112, 128])
    r = match_peaks(a, d, 13)
    assert r.n_matched == 2
    assert sorted(zip(r.ann_idx.tolist(), r.det_idx.tolist())) == [(0, 0), (1, 1)]


def test_missing_and_extra_peaks_and_tolerance_boundary():
    a = np.array([100, 200, 300, 400])
    d = np.array([118, 250, 401, 500])                 # 118: exactly at tolerance 18
    r = match_peaks(a, d, 18)
    assert r.n_matched == 2 and r.n_ann == 4 and r.n_det == 4
    s = r.summary(125.0)
    assert s["unmatched_annotations"] == 2 and s["unmatched_detections"] == 2
    assert s["sensitivity"] == 0.5 and s["ppv"] == 0.5
    assert match_peaks(a, np.array([119]), 18).n_matched == 0


def test_deterministic_ties_and_sorted_input():
    a = np.array([100, 120])
    d = np.array([110])                                # equidistant from both annotations
    r1, r2 = match_peaks(a, d, 18), match_peaks(a, d, 18)
    assert r1.ann_idx.tolist() == r2.ann_idx.tolist()
    with pytest.raises(ValueError):
        match_peaks(np.array([3, 1]), d, 5)


def _rec(timing, frames, ok, tgt, fs=125.0):
    from ecg_r2.beats import RecordR2
    n = len(tgt)
    z = np.zeros(n, np.int64)
    return RecordR2("mitdb", "100", "detector", fs, np.asarray(timing), np.asarray(frames, np.float32),
                    np.asarray(ok, bool), np.asarray(tgt), z, np.arange(n) * 10, np.arange(n), np.arange(n),
                    np.asarray(timing)[tgt], np.ones(n, bool), "MLII")


def test_detector_rr_uses_all_detections_including_unmatched():
    from ecg_r2.features import record_inputs
    L = 187
    timing = np.array([0, 100, 200, 300, 400])
    frames = np.random.default_rng(0).random((5, L))
    with_all = _rec(timing, frames, np.ones(5), np.array([1, 3, 4]))
    # drop the unmatched detection at 200 from the timing stream: RR_pre of target 300 changes
    t2 = np.array([0, 100, 300, 400])
    without = _rec(t2, frames[[0, 1, 3, 4]], np.ones(4), np.array([1, 2, 3]))
    x1 = record_inputs(with_all, "rr_causal")[:, -6:]
    x2 = record_inputs(without, "rr_causal")[:, -6:]
    assert np.isclose(x1[1, 0], 100 / 125.0) and np.isclose(x2[1, 0], 200 / 125.0)
    # neighbouring-beat context also follows the timing stream
    c1 = record_inputs(with_all, "ctx_causal")
    assert np.allclose(c1[1, L:2 * L], frames[2])      # x_{i-1} of target 300 is detection 200


def test_causal_context_ignores_future_beats_full_context_does_not():
    from ecg_r2.features import record_inputs
    L = 187
    rng = np.random.default_rng(1)
    timing = np.arange(0, 1200, 100)
    frames = rng.random((len(timing), L))
    tgt = np.arange(len(timing))
    a = _rec(timing, frames, np.ones(len(timing)), tgt)
    f2 = frames.copy()
    f2[-1] += 5.0                                       # change only the LAST beat
    b = _rec(timing, f2, np.ones(len(timing)), tgt)
    for fs_ in ("ctx_causal", "rr_causal", "wave"):
        xa, xb = record_inputs(a, fs_), record_inputs(b, fs_)
        assert np.allclose(xa[:-1], xb[:-1]), fs_     # earlier targets unaffected
    xa, xb = record_inputs(a, "ctx_full"), record_inputs(b, "ctx_full")
    assert not np.allclose(xa[-2], xb[-2])             # x_{i+1} of the previous target changed


def test_r2_annotation_inputs_equal_r1_inputs(synth_root, cfg_smoke):
    """With annotated peaks R2's inputs reproduce R1's exactly (all six feature sets)."""
    from revision_r1.beats import extract_record
    from revision_r1.features import record_inputs as r1_inputs
    from ecg_r2.beats import Pipeline, extract
    from ecg_r2.features import record_inputs
    d = synth_root / "physionet" / "mitdb"
    for rid in ("100", "201", "232"):
        r1 = extract_record(d, "mitdb", rid, cfg_smoke, Pipeline())
        r2 = extract(d, "mitdb", rid, cfg_smoke, Pipeline())
        assert r2.frame_ok.all()
        assert np.array_equal(r1.X, r2.frames[r2.tgt_t]) and np.array_equal(r1.y, r2.y)
        for fs_ in ("wave", "rr8", "rr_causal", "ctx_full", "ctx_causal"):
            assert np.allclose(r1_inputs(r1, 125.0, fs_), record_inputs(r2, fs_)), (rid, fs_)


def test_canonical_beat_ids_and_shared_subsample(synth_root, cfg_smoke):
    import wfdb
    from ecg_r2.beats import Pipeline, extract
    d = synth_root / "physionet" / "incartdb"
    a = extract(d, "incart", "I05", cfg_smoke, Pipeline(), cap=20)
    b = extract(d, "incart", "I05", cfg_smoke, Pipeline(peaks="detector"), cap=20)
    ids_a, ids_b = a.beat_ids(), b.beat_ids()
    assert len(set(ids_a)) == len(ids_a) and len(set(ids_b)) == len(ids_b)
    ann = wfdb.rdann(str(d / "I05"), "atr")
    db, rec, samp, idx = ids_a[0].split("|")
    assert (db, rec) == ("incart", "I05") and ann.sample[int(idx)] == int(samp)
    assert ann.symbol[0] == "+" and int(idx) >= 1        # index in the FULL annotation file
    sa = set(ids_a[a.sub].tolist())
    sb = set(ids_b[b.sub].tolist())
    assert sb <= sa                                       # detector arm subsamples the same beats
    lab_a = dict(zip(ids_a.tolist(), a.y.tolist()))
    assert all(lab_a[i] == y for i, y in zip(ids_b.tolist(), b.y.tolist()) if i in lab_a)


def test_segment_extraction_does_not_see_outside_signal(tmp_path, cfg_smoke):
    """Cutting before filtering: changing the signal OUTSIDE a segment leaves it unchanged."""
    import wfdb
    from ecg_r2.beats import Pipeline, extract
    from ecg_r2.features import record_inputs
    from ecg_r2.synthetic import write_record
    write_record(tmp_path / "a", "100", 360.0, 60.0, np.random.default_rng(3), ["MLII", "V1"])
    r = wfdb.rdrecord(str(tmp_path / "a" / "100"), physical=False)
    D = r.d_signal.copy()
    D[: int(25 * 360)] = np.random.default_rng(9).integers(-3000, 3000, (int(25 * 360), 2))
    (tmp_path / "b").mkdir()
    wfdb.wrsamp("100", fs=360, units=r.units, sig_name=r.sig_name, d_signal=D, fmt=r.fmt,
                adc_gain=r.adc_gain, baseline=r.baseline, write_dir=str(tmp_path / "b"))
    import shutil
    shutil.copy(tmp_path / "a" / "100.atr", tmp_path / "b" / "100.atr")
    seg = (30.0, 60.0)
    ea = extract(tmp_path / "a", "mitdb", "100", cfg_smoke, Pipeline(), segment=seg)
    eb = extract(tmp_path / "b", "mitdb", "100", cfg_smoke, Pipeline(), segment=seg)
    assert np.array_equal(ea.beat_ids(), eb.beat_ids())
    assert np.allclose(record_inputs(ea, "ctx_causal"), record_inputs(eb, "ctx_causal"), atol=1e-4)
    full = extract(tmp_path / "b", "mitdb", "100", cfg_smoke, Pipeline())
    assert ea.ann_sample.min() >= 30 * 360             # only beats inside the segment
    assert len(full.y) > len(ea.y)
