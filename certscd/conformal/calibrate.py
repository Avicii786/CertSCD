"""Calibration on the labeled pairs, shared by the offline analysis (scripts/feasibility_cp.py) and the certification of the
unlabeled pairs used for training (numpy only).

The labeled pairs are split once (seeded) into two disjoint halves:
  1. class sets: per-class thresholds t_c at miscoverage level ``alpha_cov``, image-level (conformal
     risk control over pairs, pooled threshold for classes in too few pairs, or in fewer than
     ``min_class_pairs``) or pixel-level;
  2. certification: for each level in ``alphas``, conformal risk control of the false-certification
     rate on the labelled UNCHANGED pixels of the second half gives the offset lam_hat; for each
     level in ``alphas_nc``, risk control of the false no-change rate on the labelled CHANGED pixels
     of the same half gives the offset of certified no-change.
``load(pair_id)`` must return (p1, p2, y1, y2, change) as in ``certscd.conformal.evaluate``:
change is 1 on changed and 0 on unchanged pixels (a bool map works too); any other value (255,
unlabeled) is neither, so unlabeled pixels never enter a risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from certscd.conformal.cp import (certified_counts, class_quantiles, class_scores, coverage_counts,
                                   crc_class_thresholds, crc_threshold, disjoint_threshold,
                                   singleton_agreement_threshold)


@dataclass
class Calibration:
    thresholds: np.ndarray            # (N,) class thresholds t_c
    used_pooled: np.ndarray           # (N,) bool: class on the pooled threshold
    pooled: float | None              # pooled threshold (image-level only)
    alphas: list[float]
    lam_hats: list[float]             # one offset per alpha (+inf: not attainable)
    class_pairs: list[str]
    certification_pairs: list[str]
    units: dict = field(default_factory=dict)   # calibration units per class (pairs or pixels)
    unit_name: str = "pairs"
    alphas_nc: list = field(default_factory=list)
    lam_ncs: list = field(default_factory=list)  # one no-change offset per alpha_nc (+inf: not attainable)


def split_calibration_pairs(cal_ids: Sequence[str], crc_share: float, seed: int) -> tuple[list[str], list[str]]:
    """(class-set pairs, certification pairs): a seeded split of the labeled pairs."""
    order = sorted(cal_ids)
    np.random.default_rng(seed).shuffle(order)
    n_crc = int(round(crc_share * len(order)))
    if not 0 < n_crc < len(order):
        raise ValueError(f"crc_share {crc_share} must leave pairs for both calibrations ({len(order)} labeled pairs)")
    return order[n_crc:], order[:n_crc]


def calibrate(load: Callable, cal_ids: Sequence[str], class_names: Sequence[str], *, calibration: str = "image",
              alpha_cov: float = 0.1, alphas: Sequence[float] = (0.1,), crc_share: float = 0.5,
              seed: int = 0, alphas_nc: Sequence[float] = (), min_class_pairs: int = 0) -> Calibration:
    if calibration not in ("image", "pixel"):
        raise ValueError("calibration must be 'image' or 'pixel'")
    cal_cls, cal_crc = split_calibration_pairs(cal_ids, crc_share, seed)
    names = list(class_names)
    used_pooled = np.zeros(len(names), dtype=bool)
    pooled = None
    if calibration == "image":
        n_pairs, miss_pairs = [], []
        for sid in cal_cls:
            p1, p2, y1, y2, _ = load(sid)
            (na, ma), (nb, mb) = coverage_counts(p1, y1), coverage_counts(p2, y2)
            n_pairs.append(na + nb)
            miss_pairs.append(ma + mb)
        n_pairs, miss_pairs = np.stack(n_pairs), np.stack(miss_pairs)
        t, used_pooled, pooled = crc_class_thresholds(n_pairs, miss_pairs, alpha_cov, min_pairs=min_class_pairs)
        units = {nm: int((n_pairs[:, c] > 0).sum()) for c, nm in enumerate(names)}
        unit_name = "pairs"
    else:
        per_class = [[] for _ in names]
        for sid in cal_cls:
            p1, p2, y1, y2, _ = load(sid)
            for p, y in ((p1, y1), (p2, y2)):
                for c, s in enumerate(class_scores(p, y)):
                    per_class[c].append(s)
        per_class = [np.concatenate(s) if s else np.zeros(0, np.float32) for s in per_class]
        t = class_quantiles(per_class, alpha_cov)
        units = {nm: len(s) for nm, s in zip(names, per_class)}
        unit_name = "pixels"
    if not np.all(np.isfinite(t)):
        raise ValueError("too few calibration pairs: a class threshold is infinite (the class would be in every "
                         "set and nothing could be certified)")
    losses, nc_losses = [], []
    for sid in cal_crc:
        p1, p2, _, _, change = load(sid)
        change = np.asarray(change)
        changed, unch = change == 1, change == 0
        if unch.any():
            losses.append(certified_counts(disjoint_threshold(p1, p2, t)[unch]) / unch.sum())
        if alphas_nc and changed.any():
            nc_losses.append(certified_counts(singleton_agreement_threshold(p1, p2, t)[changed]) / changed.sum())
    if not losses:
        raise ValueError("no unchanged pixels in the certification pairs")
    losses = np.stack(losses)
    lam_hats = [crc_threshold(losses, a) for a in alphas]
    if alphas_nc and not nc_losses:
        raise ValueError("no changed pixels in the certification pairs")
    lam_ncs = [crc_threshold(np.stack(nc_losses), a) for a in alphas_nc] if alphas_nc else []
    return Calibration(thresholds=t, used_pooled=used_pooled, pooled=pooled, alphas=list(alphas), lam_hats=lam_hats,
                       class_pairs=list(cal_cls), certification_pairs=list(cal_crc), units=units, unit_name=unit_name,
                       alphas_nc=list(alphas_nc), lam_ncs=lam_ncs)


__all__ = ["Calibration", "split_calibration_pairs", "calibrate"]
