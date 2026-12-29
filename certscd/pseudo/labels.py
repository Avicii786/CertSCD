"""Pseudo-label container and the logical consistency check of an SCD triplet.

Target format (same as losses/targets.py): IGNORE_INDEX (255) = no label.

Transition frames (decide what is logically inconsistent):
  general (default): only "unchanged, but different classes". A same-class change is valid:
                     SECOND has 4.23 % of changed training pixels building -> building
                     (rebuilds; label audit, scripts/audit_labels.py).
  strict           : additionally "changed, but the same class at both dates". Valid only
                     where the label audit finds no same-class change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from certscd.constants import IGNORE_INDEX

FRAMES = ("general", "strict")


def check_frame(frame: str) -> None:
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}, got {frame!r}")


def inconsistent_mask(change: torch.Tensor, sem1: torch.Tensor, sem2: torch.Tensor,
                      frame: str = "general") -> torch.Tensor:
    """Pixels whose (change, class t1, class t2) triplet is logically impossible.

    Only fully specified triplets (both classes known) can be inconsistent.
    """
    check_frame(frame)
    both = (sem1 != IGNORE_INDEX) & (sem2 != IGNORE_INDEX)
    bad = both & (change == 0) & (sem1 != sem2)
    if frame == "strict":
        bad = bad | (both & (change == 1) & (sem1 == sem2))
    return bad


@dataclass
class PseudoLabels:
    change: torch.Tensor   # (B,H,W) long: 0 unchanged, 1 changed, 255 ignore
    sem1: torch.Tensor     # (B,H,W) long: 0..N-1 or 255 (top-1 class of a set label)
    sem2: torch.Tensor
    set1: Optional[torch.Tensor] = None   # second class of a two-class set label, else 255
    set2: Optional[torch.Tensor] = None
    weight: Optional[torch.Tensor] = None  # (B,H,W) float per-pixel loss weight, else None
    bits1: Optional[torch.Tensor] = None   # (B,H,W) long class-set bitmask (bit c = class c), 0 = none
    bits2: Optional[torch.Tensor] = None   # (set-valued class targets of any size, e.g. from the VLM)

    def as_maps(self) -> dict[str, torch.Tensor]:
        maps = {"change": self.change, "sem1": self.sem1, "sem2": self.sem2}
        if self.set1 is not None:
            maps.update(set1=self.set1, set2=self.set2)
        if self.weight is not None:
            maps["weight"] = self.weight
        if self.bits1 is not None:
            maps.update(bits1=self.bits1, bits2=self.bits2)
        return maps

    def single(self, date: int) -> torch.Tensor:
        """Single-class labels of one date (set labels -> IGNORE_INDEX)."""
        sem, st = (self.sem1, self.set1) if date == 1 else (self.sem2, self.set2)
        return sem if st is None else torch.where(st != IGNORE_INDEX, torch.full_like(sem, IGNORE_INDEX), sem)


__all__ = ["FRAMES", "check_frame", "inconsistent_mask", "PseudoLabels"]
