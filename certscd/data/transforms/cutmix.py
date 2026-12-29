"""Paired CutMix for bi-temporal SCD.

ONE box per sample, shared by T1, T2 and every pseudo-label / mask map, pasted
from a shuffled partner in the batch. Values inside the
box are COPIED from the partner's original maps (never blended), so integer
label maps and ignore codes stay exact. Maps may have different spatial sizes;
the same normalised box is scaled to each.
"""

from __future__ import annotations

import math

import torch


def rand_bbox(h: int, w: int, lam: float, generator=None) -> tuple[int, int, int, int]:
    """Random box covering about (1 - lam) of the image (clipped at the borders)."""
    ratio = math.sqrt(1.0 - lam)
    bw, bh = int(w * ratio), int(h * ratio)
    cx = int(torch.randint(0, w, (1,), generator=generator).item())
    cy = int(torch.randint(0, h, (1,), generator=generator).item())
    x1, y1 = max(cx - bw // 2, 0), max(cy - bh // 2, 0)
    x2, y2 = min(cx + bw // 2, w), min(cy + bh // 2, h)
    return x1, y1, x2, y2


def paired_cutmix(
    maps: dict[str, torch.Tensor],
    *,
    lam_range: tuple[float, float] = (0.25, 0.75),
    p_apply: float = 1.0,
    generator=None,
    return_boxes: bool = False,
):
    """Mix every tensor in ``maps`` with one shared box per sample.

    ``maps``: dict of batched tensors, (N,C,H,W) images or (N,H,W) label maps.
    Returns the mixed dict (clones). With ``return_boxes`` also returns a list
    of (i, j, x1, y1, x2, y2) in the reference resolution (for tests).
    """
    ref = next(iter(maps.values()))
    n = ref.shape[0]
    h, w = ref.shape[-2], ref.shape[-1]
    perm = torch.randperm(n, generator=generator)
    out = {k: v.clone() for k, v in maps.items()}
    boxes = []
    for i in range(n):
        if torch.rand(1, generator=generator).item() > p_apply:
            continue
        lam = lam_range[0] + (lam_range[1] - lam_range[0]) * torch.rand(1, generator=generator).item()
        x1, y1, x2, y2 = rand_bbox(h, w, lam, generator=generator)
        if x2 <= x1 or y2 <= y1:
            continue
        j = int(perm[i].item())
        boxes.append((i, j, x1, y1, x2, y2))
        for k, v in out.items():
            src = maps[k]
            mh, mw = v.shape[-2], v.shape[-1]
            mx1, mx2 = round(x1 * mw / w), round(x2 * mw / w)
            my1, my2 = round(y1 * mh / h), round(y2 * mh / h)
            if mx2 <= mx1 or my2 <= my1:
                continue
            if v.dim() == 4:
                v[i, :, my1:my2, mx1:mx2] = src[j, :, my1:my2, mx1:mx2]
            else:
                v[i, my1:my2, mx1:mx2] = src[j, my1:my2, mx1:mx2]
    return (out, boxes) if return_boxes else out


__all__ = ["rand_bbox", "paired_cutmix"]
