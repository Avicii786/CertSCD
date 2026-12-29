"""SCD metrics vs an independent implementation of the Eval_SCD.py algorithm."""

import math

import numpy as np
import pytest
import torch

from certscd.metrics import SCDMetrics, metrics_from_hist


def reference(hist_pred_rows: np.ndarray) -> dict:
    """Ding et al.'s algorithm, written independently, with ROWS = PREDICTION as in Eval_SCD.py."""
    hist = hist_pred_rows.astype(np.float64)
    hist_fg = hist[1:, 1:]
    c2 = np.zeros((2, 2))
    c2[0][0] = hist[0][0]
    c2[0][1] = hist.sum(1)[0] - hist[0][0]
    c2[1][0] = hist.sum(0)[0] - hist[0][0]
    c2[1][1] = hist_fg.sum()
    hist_n0 = hist.copy()
    hist_n0[0][0] = 0
    po = np.diag(hist_n0).sum() / hist_n0.sum()
    pe = (hist_n0.sum(1) * hist_n0.sum(0)).sum() / hist_n0.sum() ** 2
    kappa = (po - pe) / (1 - pe)
    iu = np.diag(c2) / (c2.sum(1) + c2.sum(0) - np.diag(c2))
    sek = kappa * math.exp(iu[1]) / math.e
    total = hist.sum()
    pred_change = total - hist.sum(1)[0]
    label_change = total - hist.sum(0)[0]
    tp = np.diag(hist[1:, 1:]).sum()
    p, r = tp / pred_change, tp / label_change
    return {"sek": sek, "miou": iu.mean(), "fscd": 2 * p * r / (p + r)}


@pytest.mark.parametrize("seed", range(5))
def test_metrics_match_reference_and_are_orientation_free(seed):
    rng = np.random.default_rng(seed)
    hist = rng.integers(0, 500, size=(7, 7))
    hist[0, 0] = 50_000
    ours = metrics_from_hist(hist)          # rows = GT
    ref = reference(hist.T)                 # same data, rows = prediction
    for k in ("sek", "miou", "fscd"):
        assert ours[k] == pytest.approx(ref[k], rel=1e-12, abs=1e-12)


def test_perfect_prediction():
    gt = torch.tensor([[0, 0, 3], [0, 5, 5]])
    m = SCDMetrics(7)
    m.update(gt, gt, gt, gt)
    out = m.compute()
    assert out["sek"] == pytest.approx(1.0) and out["miou"] == pytest.approx(1.0)
    assert out["fscd"] == pytest.approx(1.0) and out["oa"] == pytest.approx(1.0)


def test_ignore_pixels_are_skipped():
    gt = torch.tensor([[0, 255], [2, 2]])
    pred = torch.tensor([[0, 4], [2, 2]])
    m = SCDMetrics(7)
    m.update(pred, pred, gt, gt)
    assert int(m.hist.sum()) == 6
