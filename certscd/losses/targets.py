"""Training targets in ONE format for ground truth and pseudo-labels.

    change : (B,H,W) long, 0 unchanged / 1 changed / 255 ignore
    sem1   : (B,H,W) long, t1 class 0..N-1 (head index = label - 1) / 255 ignore
    sem2   : (B,H,W) long, t2 class 0..N-1 / 255 ignore

What the three maps mean together (one transition hypothesis per pixel):
    change == 0                         -> unchanged (classes unknown: datasets label
                                           land cover on changed pixels only)
    change == 1, sem1 and sem2 known    -> changed, i -> j
    change == 1, only sem1 known        -> changed, from i (t2 class unknown)
    change == 1, only sem2 known        -> changed, to j (t1 class unknown)
    change == 1, neither known          -> changed (classes unknown)
    change == 255                       -> ignored
"""

from __future__ import annotations

import torch

from certscd.constants import IGNORE_INDEX


def gt_targets(label_t1: torch.Tensor, label_t2: torch.Tensor, change: torch.Tensor,
               num_lulc: int) -> dict[str, torch.Tensor]:
    """Targets from ground truth (labels 0 = no change, 1..N; 255 = padding)."""
    ign = torch.full_like(label_t1, IGNORE_INDEX)
    changed = change == 1
    ok1 = changed & (label_t1 >= 1) & (label_t1 <= num_lulc)
    ok2 = changed & (label_t2 >= 1) & (label_t2 <= num_lulc)
    return {
        "change": change.long(),
        "sem1": torch.where(ok1, label_t1 - 1, ign).long(),
        "sem2": torch.where(ok2, label_t2 - 1, ign).long(),
    }


__all__ = ["gt_targets"]
