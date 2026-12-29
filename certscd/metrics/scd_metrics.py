"""SCD evaluation metrics.

All metrics come from one confusion matrix ``hist`` (num_classes x num_classes,
rows = ground truth, cols = prediction, index 0 = no change) accumulated over
the whole evaluation set; T1 and T2 maps are both added to the same matrix.

This reproduces the SECOND / Bi-SRNet / SCanNet ``Eval_SCD.py`` algorithm. The
reference builds its matrix with rows = prediction; every metric below (IoU,
kappa, the harmonic-mean F) is invariant to transposing the matrix, so the
numbers are identical (tests/test_metrics.py checks this).

  * SeK     kappa of hist with the (0,0) cell zeroed, times exp(IoU_change)/e
  * mIoU    mean of no-change IoU and change IoU from the 2x2 collapse
  * F_scd   harmonic mean of semantic-change precision / recall (a changed pixel
            counts as correct only with the correct land-cover class)
  * OA      overall pixel accuracy of the full matrix (NOTE: the reference
            script reports a per-image average accuracy instead; use OA only
            as a diagnostic)
  * Score   0.3 * mIoU + 0.7 * SeK (SECOND challenge composite)
"""

from __future__ import annotations

import math

import numpy as np
import torch


def cal_kappa(hist: np.ndarray) -> float:
    if hist.sum() == 0:
        return 0.0
    po = np.diag(hist).sum() / hist.sum()
    pe = np.matmul(hist.sum(1), hist.sum(0)) / hist.sum() ** 2
    if pe == 1:
        return 0.0
    return float((po - pe) / (1 - pe))


def metrics_from_hist(hist: np.ndarray) -> dict[str, float]:
    hist = hist.astype(np.float64)
    eps = 1e-10
    total = hist.sum()
    keys = ("sek", "score", "miou", "oa", "fscd", "f1_bcd", "iou_change", "iou_nochange",
            "precision_bcd", "recall_bcd")
    if total == 0:
        return {k: 0.0 for k in keys}
    oa = float(np.diag(hist).sum() / total)
    row, col = hist.sum(1), hist.sum(0)
    hist_fg = hist[1:, 1:]
    c2 = np.zeros((2, 2))
    c2[0, 0] = hist[0, 0]
    c2[0, 1] = row[0] - hist[0, 0]   # GT no-change, predicted change
    c2[1, 0] = col[0] - hist[0, 0]   # GT change, predicted no-change
    c2[1, 1] = hist_fg.sum()
    iu = np.diag(c2) / (c2.sum(1) + c2.sum(0) - np.diag(c2) + eps)
    iou_nochange, iou_change = float(iu[0]), float(iu[1])
    miou = (iou_nochange + iou_change) / 2.0
    hist_n0 = hist.copy()
    hist_n0[0, 0] = 0
    sek = float(cal_kappa(hist_n0) * math.exp(iou_change) / math.e)
    sc_tp = float(np.diag(hist_fg).sum())
    sc_p = sc_tp / (total - col[0] + eps)
    sc_r = sc_tp / (total - row[0] + eps)
    fscd = 0.0 if sc_p + sc_r == 0 else 2 * sc_p * sc_r / (sc_p + sc_r)
    tp, fp, fn = c2[1, 1], c2[0, 1], c2[1, 0]
    p_bcd, r_bcd = tp / (tp + fp + eps), tp / (tp + fn + eps)
    f1_bcd = 0.0 if p_bcd + r_bcd == 0 else 2 * p_bcd * r_bcd / (p_bcd + r_bcd)
    return {"sek": sek, "score": 0.3 * miou + 0.7 * sek, "miou": miou, "oa": oa, "fscd": fscd,
            "f1_bcd": float(f1_bcd), "iou_change": iou_change, "iou_nochange": iou_nochange,
            "precision_bcd": float(p_bcd), "recall_bcd": float(r_bcd)}


class SCDMetrics:
    """Stateful accumulator. Predicted maps must already carry 0 where the model
    predicts no change (SCD map = land-cover argmax masked by the change map)."""

    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.hist = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def reset(self) -> None:
        self.hist = torch.zeros_like(self.hist)

    def _accumulate_one(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        pred, gt = pred.detach().reshape(-1), gt.detach().reshape(-1)
        valid = (gt >= 0) & (gt < self.num_classes) & (gt != self.ignore_index)
        pred = pred[valid].clamp(0, self.num_classes - 1).long()
        gt = gt[valid].long()
        binc = torch.bincount(gt * self.num_classes + pred, minlength=self.num_classes ** 2)
        self.hist += binc.reshape(self.num_classes, self.num_classes).to(self.hist.device)

    def update(self, pred_t1, pred_t2, gt_t1, gt_t2) -> None:
        if self.hist.device != pred_t1.device:
            self.hist = self.hist.to(pred_t1.device)
        self._accumulate_one(pred_t1, gt_t1)
        self._accumulate_one(pred_t2, gt_t2)

    def all_reduce(self) -> None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            h = self.hist.clone()
            torch.distributed.all_reduce(h, op=torch.distributed.ReduceOp.SUM)
            self.hist = h

    def compute(self) -> dict[str, float]:
        return metrics_from_hist(self.hist.double().cpu().numpy())

    def compute_and_reset(self) -> dict[str, float]:
        out = self.compute()
        self.reset()
        return out


__all__ = ["SCDMetrics", "cal_kappa", "metrics_from_hist"]
