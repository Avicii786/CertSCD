"""Conformal certification of changes from per-date class probabilities (numpy only).

Inputs per image pair: class probabilities p1, p2 of shape (N, H, W) (e.g. a VLM teacher),
classes 0..N-1. Scores live on the 1/255 grid of the teacher cache, so every comparison is
done in exact integer units (``SCALE`` = 255).

1. Class sets. Nonconformity of class c at a pixel: s_c = 1 - p_c. With per-class thresholds
   t_c and an offset lam,

       C_lam(x) = {c : s_c(x) <= t_c + lam}  U  {argmax_c p_c(x)}

   The top-1 class is always included, so sets are never empty and grow monotonically with
   lam (both needed for risk control). The thresholds t_c are calibrated either
     * image-level (default): conformal risk control over calibration PAIRS of the loss
       "fraction of the pair's class-c pixels whose class is not in the set" (expected
       miscoverage <= alpha for a new pair; pixels inside a pair may be correlated), with a
       pooled common threshold for classes present in too few pairs (fewer than a chosen minimum,
       or too few for a finite threshold: near that limit the 1/(n+1) term forces t_c towards 1
       and the class would enter almost every set); or
     * pixel-level: split-conformal quantile of the pooled pixel scores (assumes exchangeable
       pixels, which spatial correlation violates).
   Calibration uses changed pixels only: land cover is labelled on changed pixels only.

2. Certified change. An unchanged pixel keeps its class, so disjoint sets whose classes cover
   the truth imply a change: C_lam(x1) n C_lam(x2) = {} => "changed". The converse is not used
   (same-class changes, e.g. rebuilt buildings, exist on SECOND). ``disjoint_threshold`` returns
   lam*(x) = min_c max(d1_c, d2_c), d_c = s_c - t_c (top-1 class: -inf); the pixel is
   certified at offset lam iff lam < lam*(x). lam may be negative (smaller sets than the
   calibrated ones); at lam = -1 the sets are the top-1 classes only, i.e. post-classification
   comparison.

2b. Certified no-change. A pixel is certified unchanged at offset lam when the sets of both
   dates are the SAME SINGLE class. ``singleton_agreement_threshold`` returns mu*(x): this holds
   iff lam < mu*(x) (sets grow with lam, so fewer pixels qualify). Same-class changes (rebuilds)
   can be certified unchanged; they count as errors in the risk control below, so the bound
   covers them.

3. Conformal risk control (Angelopoulos et al., "Conformal Risk Control", ICLR 2024) of the
   false-certification rate. On calibration pair i, L_i(lam) = fraction of its labelled
   UNCHANGED pixels certified as changed: bounded in [0, 1], non-increasing in lam. With n pairs,
   lam_hat = min{lam : n / (n + 1) * mean_i L_i(lam) + 1 / (n + 1) <= alpha} gives
   E[L_test(lam_hat)] <= alpha for an exchangeable test pair. For certified no-change the loss is
   the fraction of the pair's labelled CHANGED pixels certified unchanged (also non-increasing in
   lam), giving its own offset. The guarantee is on the change
   decision; the class sets of certified pixels (offset 0) carry the class-coverage calibration.
   The two calibrations must use disjoint pairs.
"""

from __future__ import annotations

import numpy as np

SCALE = 255
_BIG = 10 ** 6                                          # "infinite" margin, in units
T_GRID = np.arange(0, SCALE + 1) / SCALE                # class thresholds t
LAM_GRID = np.arange(-SCALE, SCALE + 1) / SCALE         # certification offsets lam


def to_units(x) -> np.ndarray:
    """Float values on the 1/255 grid (or +-inf) -> integer units."""
    x = np.asarray(x, dtype=np.float64)
    u = np.rint(np.clip(np.nan_to_num(x, posinf=0.0, neginf=0.0), -1e3, 1e3) * SCALE)
    u = np.where(np.isposinf(x), _BIG, np.where(np.isneginf(x), -_BIG, u))
    return u.astype(np.int64)


def score_units(p: np.ndarray) -> np.ndarray:
    """Nonconformity 1 - p in integer units 0..255."""
    return np.rint((1.0 - np.asarray(p, dtype=np.float64)) * SCALE).astype(np.int64)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score; +inf when n is
    too small for that rank (the class is then always in the set)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = s.size
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


def class_quantiles(scores_by_class: list[np.ndarray], alpha: float) -> np.ndarray:
    """(N,) pixel-level class-conditional quantiles from the calibration scores of each class."""
    return np.array([conformal_quantile(s, alpha) for s in scores_by_class], dtype=np.float64)


def class_scores(p: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """Nonconformity 1 - p_y (on the 1/255 grid) of pixels whose class is known, per class.

    p: (N, H, W) probabilities; y: (H, W) class index 0..N-1, or < 0 for "unknown"."""
    s = score_units(p)
    return [(s[c][y == c] / SCALE).astype(np.float32) for c in range(p.shape[0])]


def coverage_counts(p: np.ndarray, y: np.ndarray, grid: np.ndarray = T_GRID) -> tuple[np.ndarray, np.ndarray]:
    """For one image: (n, miss) with n[c] = number of class-c pixels and miss[c, g] = number of
    them whose class is NOT in the set at threshold t = grid[g] (offset 0). Non-increasing in t."""
    n_cls = p.shape[0]
    s = score_units(p)
    top = np.asarray(p).argmax(0)
    gu = to_units(grid)
    n = np.zeros(n_cls, dtype=np.int64)
    miss = np.zeros((n_cls, len(grid)), dtype=np.int64)
    for c in range(n_cls):
        m = y == c
        n[c] = int(m.sum())
        if n[c]:
            v = np.sort(s[c][m & (top != c)])          # the top-1 class is always covered
            miss[c] = v.size - np.searchsorted(v, gu, side="right")
    return n, miss


def crc_threshold(losses: np.ndarray, alpha: float, grid: np.ndarray = LAM_GRID, bound: float = 1.0) -> float:
    """Conformal risk control: smallest value in ``grid`` with
    n / (n + 1) * mean_i L_i + bound / (n + 1) <= alpha.

    losses: (n_units, len(grid)), each row non-increasing along the grid. Returns +inf if no grid
    value qualifies."""
    losses = np.asarray(losses, dtype=np.float64)
    n = losses.shape[0]
    if n == 0:
        return float("inf")
    if np.any(np.diff(losses, axis=1) > 1e-12):
        raise ValueError("each loss row must be non-increasing along the grid")
    risk = n / (n + 1.0) * losses.mean(0) + bound / (n + 1.0)
    ok = np.nonzero(risk <= alpha)[0]
    return float(grid[ok[0]]) if ok.size else float("inf")


def crc_class_thresholds(n_pairs: np.ndarray, miss_pairs: np.ndarray, alpha: float,
                         grid: np.ndarray = T_GRID, min_pairs: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Image-level class thresholds by conformal risk control over calibration pairs.

    n_pairs: (P, N) class pixel counts per pair; miss_pairs: (P, N, G) uncovered counts.
    Per class, the units are the pairs containing it. A class present in fewer than ``min_pairs``
    pairs, or in too few pairs for the bound (threshold +inf), gets the pooled threshold,
    calibrated on all classes together with one common threshold. Returns (t, used_pooled, pooled)."""
    n_pairs = np.asarray(n_pairs)
    miss_pairs = np.asarray(miss_pairs)
    n_cls = n_pairs.shape[1]
    t = np.full(n_cls, np.inf)
    for c in range(n_cls):
        rows = n_pairs[:, c] > 0
        if rows.any() and rows.sum() >= min_pairs:
            t[c] = crc_threshold(miss_pairs[rows, c] / n_pairs[rows, c][:, None], alpha, grid)
    rows = n_pairs.sum(1) > 0
    pooled = crc_threshold(miss_pairs[rows].sum(1) / n_pairs[rows].sum(1)[:, None], alpha, grid) \
        if rows.any() else float("inf")
    used_pooled = ~np.isfinite(t)
    t[used_pooled] = pooled
    return t, used_pooled, pooled


def _margin_units(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(N, H, W) d_c = s_c - t_c in units; the top-1 class gets -BIG (always in the set)."""
    d = score_units(p) - to_units(t)[:, None, None]
    top = np.asarray(p).argmax(0)
    np.put_along_axis(d, top[None], -_BIG, axis=0)
    return d


def prediction_sets(p: np.ndarray, t: np.ndarray, lam: float = 0.0) -> np.ndarray:
    """(N, H, W) bool: membership of each class in C_lam."""
    return _margin_units(p, t) <= to_units(lam)


def disjoint_threshold(p1: np.ndarray, p2: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(H, W) lam*(x) (float on the 1/255 grid, or -inf): the sets intersect iff lam >= lam*(x)."""
    m = np.maximum(_margin_units(p1, t), _margin_units(p2, t)).min(0)
    return np.where(m <= -_BIG // 2, -np.inf, m / SCALE)


def certified_change(p1: np.ndarray, p2: np.ndarray, t: np.ndarray, lam: float) -> np.ndarray:
    """(H, W) bool: disjoint sets at offset lam."""
    return disjoint_threshold(p1, p2, t) > lam


def singleton_agreement_threshold(p1: np.ndarray, p2: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(H, W) mu*(x) (float on the 1/255 grid, or -inf): both sets are the same single class iff
    lam < mu*(x). A set is a singleton at lam iff every non-top class has d_c > lam, i.e. lam is below
    the second-smallest margin; the two singletons agree iff the top-1 classes agree."""
    if p1.shape[0] < 2:
        raise ValueError("need at least two classes")
    s1 = np.partition(_margin_units(p1, t), 1, axis=0)[1]
    s2 = np.partition(_margin_units(p2, t), 1, axis=0)[1]
    same_top = np.asarray(p1).argmax(0) == np.asarray(p2).argmax(0)
    m = np.minimum(s1, s2)
    return np.where(same_top & (m > -_BIG // 2), m / SCALE, -np.inf)


def certified_nochange(p1: np.ndarray, p2: np.ndarray, t: np.ndarray, lam: float) -> np.ndarray:
    """(H, W) bool: both dates' sets are the same single class at offset lam."""
    return singleton_agreement_threshold(p1, p2, t) > lam


def certified_counts(lam_star: np.ndarray, grid: np.ndarray = LAM_GRID) -> np.ndarray:
    """(len(grid),) number of pixels certified at each lam of the grid: #{lam* > lam}."""
    v = np.sort(np.asarray(lam_star, dtype=np.float64).ravel())
    return v.size - np.searchsorted(v, grid, side="right")


__all__ = ["SCALE", "T_GRID", "LAM_GRID", "to_units", "score_units", "conformal_quantile", "class_quantiles",
           "class_scores", "coverage_counts", "crc_threshold", "crc_class_thresholds", "prediction_sets",
           "disjoint_threshold", "certified_change", "singleton_agreement_threshold", "certified_nochange",
           "certified_counts"]
