"""Conformal certification core and evaluation (numpy only): units, quantiles, image-level class
calibration, sets, disjointness, risk control, and the evaluation counters."""

import numpy as np
import pytest

from certscd.conformal.cp import (LAM_GRID, SCALE, T_GRID, certified_change, certified_counts, class_quantiles,
                                   class_scores, conformal_quantile, coverage_counts, crc_class_thresholds,
                                   crc_threshold, disjoint_threshold, prediction_sets, score_units, to_units)
from certscd.conformal.evaluate import PCC_T, add_stats, matched_pcc, pair_stats, precision_at_recall, summarize


def _probs(rng, n=4, h=6, w=7, sharp=3.0):
    z = rng.normal(size=(n, h, w)) * sharp
    e = np.exp(z - z.max(0, keepdims=True))
    return np.rint(e / e.sum(0, keepdims=True) * SCALE) / SCALE      # on the cache's 1/255 grid


# --------------------------------------------------------------------------- units and quantiles

def test_units_are_exact_and_handle_infinity():
    assert to_units([0.0, 1 / 255, -1.0, 0.4]).tolist() == [0, 1, -255, 102]
    assert to_units(np.inf) > 10 ** 5 and to_units(-np.inf) < -10 ** 5
    assert score_units(np.array([0.0, 1.0, 100 / 255])).tolist() == [255, 0, 155]
    assert T_GRID[0] == 0 and T_GRID[-1] == 1 and LAM_GRID[0] == -1 and LAM_GRID[-1] == 1


def test_conformal_quantile_rank_and_small_n():
    s = np.arange(1, 11) / 10.0
    assert conformal_quantile(s, 0.2) == pytest.approx(0.9)
    assert conformal_quantile(s, 0.05) == float("inf")
    assert conformal_quantile(np.array([]), 0.1) == float("inf")
    with pytest.raises(ValueError):
        conformal_quantile(s, 0.0)


def test_pixel_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    q = conformal_quantile(rng.random(2000), 0.1)
    assert (rng.random(4000) <= q).mean() >= 0.88


# --------------------------------------------------------------------------- sets and certification

def test_sets_contain_top1_grow_with_lambda_and_reduce_to_top1_at_minus_one():
    rng = np.random.default_rng(1)
    p = _probs(rng)
    t = np.full(p.shape[0], 0.5)
    top_only = prediction_sets(p, t, -1.0)
    assert np.array_equal(top_only.sum(0), np.ones(p.shape[1:])) and np.array_equal(top_only.argmax(0), p.argmax(0))
    prev = top_only
    for lam in np.linspace(-1, 1, 9):
        cur = prediction_sets(p, t, lam)
        assert np.all(cur >= prev)
        prev = cur
    assert prediction_sets(p, t, 1.0).all()


def test_disjoint_threshold_matches_brute_force_including_negative_offsets():
    rng = np.random.default_rng(2)
    p1, p2 = _probs(rng), _probs(rng)
    t = np.rint(rng.random(4) * 0.6 * SCALE) / SCALE
    lam_star = disjoint_threshold(p1, p2, t)
    for lam in LAM_GRID[::17]:
        disjoint = ~(prediction_sets(p1, t, lam) & prediction_sets(p2, t, lam)).any(0)
        assert np.array_equal(disjoint, certified_change(p1, p2, t, lam))
        assert np.array_equal(disjoint, lam_star > lam)


def test_certification_at_minus_one_is_post_classification_comparison():
    rng = np.random.default_rng(3)
    p1, p2 = _probs(rng), _probs(rng)
    t = np.full(4, 0.5)
    assert np.array_equal(certified_change(p1, p2, t, -1.0), p1.argmax(0) != p2.argmax(0))


def test_certified_counts_are_non_increasing_and_exact():
    rng = np.random.default_rng(4)
    lam_star = np.append(np.rint(rng.normal(0.1, 0.3, 500) * SCALE) / SCALE, -np.inf)
    c = certified_counts(lam_star)
    assert np.all(np.diff(c) <= 0) and len(c) == len(LAM_GRID)
    for i in (0, 100, 255, 400, 510):
        assert c[i] == int((lam_star > LAM_GRID[i]).sum())


# --------------------------------------------------------------------------- risk control

def test_crc_picks_smallest_valid_value_and_rejects_bad_rows():
    grid = np.linspace(0, 1, 101)
    n = 9
    losses = np.tile(np.linspace(0.5, 0.0, grid.size), (n, 1))
    lam = crc_threshold(losses, alpha=0.2, grid=grid)
    j = int(np.where(grid == lam)[0][0])
    risk = lambda k: n / (n + 1) * losses[0, k] + 1 / (n + 1)
    assert risk(j) <= 0.2 and (j == 0 or risk(j - 1) > 0.2)
    assert crc_threshold(losses, alpha=0.05, grid=grid) == float("inf")
    with pytest.raises(ValueError):
        crc_threshold(losses[:, ::-1], alpha=0.2, grid=grid)


def test_coverage_counts_match_brute_force():
    rng = np.random.default_rng(5)
    p = _probs(rng, h=10, w=10)
    y = np.where(rng.random((10, 10)) < 0.6, rng.integers(0, 4, (10, 10)), -1)
    n, miss = coverage_counts(p, y)
    assert n.tolist() == [int((y == c).sum()) for c in range(4)]
    for g in (0, 60, 128, 200, 255):
        for c in range(4):
            t = np.full(4, 1.0)
            t[c] = T_GRID[g]
            covered = prediction_sets(p, t, 0.0)[c]
            assert miss[c, g] == int(((y == c) & ~covered).sum())
    assert np.all(np.diff(miss, axis=1) <= 0)


def test_class_thresholds_fall_back_to_pooled_for_rare_classes():
    rng = np.random.default_rng(6)
    pairs = []
    for i in range(40):
        p = _probs(rng, n=3, h=8, w=8)
        y = rng.integers(0, 2, (8, 8))           # classes 0 and 1 in every pair
        if i < 2:
            y[0, 0] = 2                           # class 2 in only two pairs
        pairs.append(coverage_counts(p, y))
    n = np.stack([a for a, _ in pairs])
    miss = np.stack([b for _, b in pairs])
    t, used_pooled, pooled = crc_class_thresholds(n, miss, alpha=0.1)
    assert used_pooled.tolist() == [False, False, True] and t[2] == pooled and np.isfinite(pooled)
    for c in (0, 1):
        assert t[c] == crc_threshold(miss[:, c] / n[:, c][:, None], 0.1, T_GRID)


def _sim_pair(rng, n_cls=4, n_px=300, effect=None):
    """Unchanged-land pair: same true class at both dates; a pair-level difficulty effect."""
    y = rng.integers(0, n_cls, n_px)
    boost = 2.0 if effect is None else effect

    def probs():
        z = rng.normal(size=(n_cls, n_px)) * 1.5
        z[y, np.arange(n_px)] += boost
        e = np.exp(z - z.max(0))
        return (np.rint(e / e.sum(0) * SCALE) / SCALE)[:, None, :]
    return y[None], probs(), probs()


def test_image_level_coverage_and_false_certification_hold_on_fresh_pairs():
    rng = np.random.default_rng(7)
    alpha = 0.1
    cal_t = [_sim_pair(rng, effect=rng.uniform(0.5, 3.0)) for _ in range(60)]
    cnt = [coverage_counts(p1, y) for y, p1, _ in cal_t]
    t, used_pooled, _ = crc_class_thresholds(np.stack([a for a, _ in cnt]), np.stack([b for _, b in cnt]), alpha)
    assert not used_pooled.any()
    cal_fc = [_sim_pair(rng, effect=rng.uniform(0.5, 3.0)) for _ in range(60)]
    losses = np.stack([certified_counts(disjoint_threshold(p1, p2, t)) / y.size for y, p1, p2 in cal_fc])
    lam = crc_threshold(losses, alpha)
    assert np.isfinite(lam)
    test = [_sim_pair(rng, effect=rng.uniform(0.5, 3.0)) for _ in range(300)]
    miscov = np.mean([1 - np.take_along_axis(prediction_sets(p1, t, 0.0), y[None], 0).mean() for y, p1, _ in test])
    fc = np.mean([certified_change(p1, p2, t, lam).mean() for _, p1, p2 in test])
    assert miscov <= alpha + 0.02 and fc <= alpha + 0.02


def test_pixel_level_class_scores_are_on_the_grid():
    rng = np.random.default_rng(8)
    p = _probs(rng)
    y = rng.integers(0, 4, p.shape[1:])
    q = class_quantiles(class_scores(p, y), 0.2)
    assert np.allclose(np.rint(q * SCALE), q * SCALE)


# --------------------------------------------------------------------------- evaluation

def _pair(rng, n=4, h=8, w=9):
    p1, p2 = _probs(rng, n, h, w), _probs(rng, n, h, w)
    changed = rng.random((h, w)) < 0.4
    y1 = np.where(changed, rng.integers(0, n, (h, w)), -1)
    y2 = np.where(changed, rng.integers(0, n, (h, w)), -1)
    return p1, p2, y1, y2, changed


def test_pair_stats_match_brute_force():
    rng = np.random.default_rng(9)
    p1, p2, y1, y2, ch = _pair(rng)
    t = np.rint(rng.random(4) * 0.6 * SCALE) / SCALE
    lams = [-51 / SCALE, 0.0, 26 / SCALE, float("inf")]   # risk control returns grid values
    st = pair_stats(p1, p2, y1, y2, ch, t, lams)
    s1, s2 = prediction_sets(p1, t, 0.0), prediction_sets(p2, t, 0.0)
    hits = sum(int(s1[y1[i, j], i, j]) + int(s2[y2[i, j], i, j]) for i, j in zip(*np.nonzero(ch)))
    assert st["cov_n"] == 2 * ch.sum() and st["cov_hit"] == hits
    for k, lam in enumerate(lams):
        cert = certified_change(p1, p2, t, lam) if np.isfinite(lam) else np.zeros_like(ch)
        assert st["op"][k][:3].tolist() == [cert.sum(), (cert & ch).sum(), (cert & ~ch).sum()]
        if np.isfinite(lam):
            g = int(np.where(np.isclose(LAM_GRID, lam))[0][0])
            assert st["curve_tp"][g] == (cert & ch).sum() and st["curve_fp"][g] == (cert & ~ch).sum()
    a1, a2 = p1.argmax(0), p2.argmax(0)
    m = np.minimum(p1.max(0), p2.max(0))
    for k in (0, 30, 60):
        assert st["pcc_tp"][k] == ((a1 != a2) & (m >= PCC_T[k]) & ch).sum()


def test_summary_rates_curves_and_matched_pcc():
    rng = np.random.default_rng(10)
    tot = None
    t = np.full(4, 0.4)
    for _ in range(3):
        tot = add_stats(tot, pair_stats(*_pair(rng), t, [0.0, 0.2]))
    s = summarize(tot, ["a", "b", "c", "d"], [0.1, 0.2], [0.0, 0.2])
    assert len(tot["fc"]) == 3 and set(s["operating_points"]) == {"0.1", "0.2"}
    op = s["operating_points"]["0.1"]
    assert 0 <= op["precision"] <= 1 and op["pcc_matched_recall"]["recall"] >= op["recall"] - 1e-12
    assert len(s["curves"]["certified"]["recall"]) == len(LAM_GRID)
    r = np.array([0.1, 0.3, 0.5])
    p = np.array([0.9, 0.7, 0.4])
    assert precision_at_recall(r, p, 0.2) == pytest.approx(0.7) and np.isnan(precision_at_recall(r, p, 0.6))
    assert matched_pcc(tot, 0.0)["t"] == 1.0 or matched_pcc(tot, 0.0)["recall"] >= 0.0


# --------------------------------------------------------------------------- certified no-change

from certscd.conformal.cp import certified_nochange, singleton_agreement_threshold  # noqa: E402


def test_singleton_agreement_matches_brute_force():
    rng = np.random.default_rng(11)
    p1 = _probs(rng)
    p2 = np.where(rng.random(p1.shape[1:]) < 0.5, p1, _probs(rng))     # many pixels with the same top-1
    t = np.rint(rng.random(4) * 0.6 * SCALE) / SCALE
    mu = singleton_agreement_threshold(p1, p2, t)
    for lam in LAM_GRID[::17]:
        s1, s2 = prediction_sets(p1, t, lam), prediction_sets(p2, t, lam)
        same_single = (s1.sum(0) == 1) & (s2.sum(0) == 1) & (s1.argmax(0) == s2.argmax(0))
        assert np.array_equal(same_single, mu > lam) and np.array_equal(same_single, certified_nochange(p1, p2, t, lam))
    assert not np.any(certified_nochange(p1, p2, t, 0.0) & certified_change(p1, p2, t, 0.0))


def test_nochange_operating_points_match_brute_force():
    rng = np.random.default_rng(12)
    p1, p2, y1, y2, ch = _pair(rng)
    y2 = np.where(ch & (rng.random(ch.shape) < 0.3), y1, y2)             # some same-class changes
    t = np.full(4, 0.5)
    lam_nc = -26 / SCALE
    st = pair_stats(p1, p2, y1, y2, ch, t, [0.0], [lam_nc])
    nc = certified_nochange(p1, p2, t, lam_nc)
    same = ch & (y1 >= 0) & (y2 >= 0) & (y1 == y2)
    assert st["nc_op"][0].tolist() == [nc.sum(), (nc & ~ch).sum(), (nc & ch).sum(), (nc & same).sum()]
    s = summarize(add_stats(None, st), ["a", "b", "c", "d"], [0.1], [0.0], alphas_nc=[0.05], lam_ncs=[lam_nc])
    pt = s["nochange_points"]["0.05"]
    assert pt["false_nochange_rate_pooled"] == pytest.approx((nc & ch).sum() / ch.sum())
    top_agree = p1.argmax(0) == p2.argmax(0)
    assert s["nochange_top1_agree"]["unchanged_recall"] == pytest.approx((top_agree & ~ch).sum() / (~ch).sum())


def test_min_pairs_sends_rare_classes_to_the_pooled_threshold():
    """A class seen in enough pairs for a finite threshold, but fewer than min_pairs, is pooled."""
    rng = np.random.default_rng(11)
    pairs = []
    for i in range(60):
        p = _probs(rng, n=3, h=8, w=8)
        y = rng.integers(0, 2, (8, 8))
        if i < 12:
            y[0, :2] = 2                          # class 2 in 12 pairs: a finite threshold exists
        pairs.append(coverage_counts(p, y))
    n = np.stack([a for a, _ in pairs])
    miss = np.stack([b for _, b in pairs])
    t0, used0, pooled0 = crc_class_thresholds(n, miss, alpha=0.1)
    assert not used0[2] and np.isfinite(t0[2])
    t20, used20, pooled20 = crc_class_thresholds(n, miss, alpha=0.1, min_pairs=20)
    assert used20.tolist() == [False, False, True] and t20[2] == pooled20 == pooled0
    assert np.array_equal(t20[:2], t0[:2])        # frequent classes are unaffected


def test_calibrate_passes_min_class_pairs_through():
    from certscd.conformal.calibrate import calibrate
    rng = np.random.default_rng(12)
    data = {}
    for i in range(80):
        p1, p2 = _probs(rng, n=3, h=8, w=8), _probs(rng, n=3, h=8, w=8)
        changed = rng.random((8, 8)) < 0.4
        y1 = np.where(changed, rng.integers(0, 2, (8, 8)), -1)
        y2 = np.where(changed, rng.integers(0, 2, (8, 8)), -1)
        if i % 2 == 0:                            # class 2 in half the pairs: about 20 of the class half
            changed[0, 0] = True
            y1[0, 0] = 2
        data[f"{i:03d}"] = (p1, p2, y1, y2, changed)
    ids = sorted(data)
    a = calibrate(data.__getitem__, ids, ["a", "b", "c"], alpha_cov=0.1, alphas=[0.2])
    b = calibrate(data.__getitem__, ids, ["a", "b", "c"], alpha_cov=0.1, alphas=[0.2], min_class_pairs=50)
    assert not a.used_pooled[2] and b.used_pooled[2]
    assert b.thresholds[2] == b.pooled
