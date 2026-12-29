"""The training objective for one forward pass of the softmax SCD network:

    L = sem_weight * (CE(sem1) + CE(sem2)) + CE(change) [+ lambda_sc * SC]

``change_balance`` = (w_unchanged, w_changed) averages the change loss per class
(Bi-SRNet / SCanNet use (0.75, 0.25)); None = plain mean over pixels.
``change_class_weight`` is the alternative (class-weighted CE); use one or the other.

The same criterion is used for labeled pairs (ground-truth targets) and for every
unlabeled view (pseudo-label targets); see losses/targets.py for the shared target
format. Optional target entries:
  * ``set1`` / ``set2``: two-class set labels (second class, else IGNORE_INDEX);
  * ``bits1`` / ``bits2``: class-set bitmask targets of any size (bit c = class c, 0 = none);
  * ``weight``: (B,H,W) per-pixel weights, multiplying every term of a pixel.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from certscd.losses.losses import masked_ce, sc_loss


class SCDCriterion:
    def __init__(
        self,
        sem_weight: float = 1.0,
        lambda_sc: float = 0.0,
        change_class_weight: Optional[Sequence[float]] = None,
        change_balance: Optional[Sequence[float]] = None,
    ) -> None:
        if change_balance is not None and change_class_weight:
            raise ValueError("use either change_class_weight or change_balance, not both")
        if change_balance is not None and len(change_balance) != 2:
            raise ValueError("change_balance needs two weights: (unchanged, changed)")
        self.sem_weight = sem_weight
        self.lambda_sc = lambda_sc
        self.change_class_weight = (torch.tensor(change_class_weight, dtype=torch.float32)
                                    if change_class_weight else None)
        self.change_balance = tuple(change_balance) if change_balance is not None else None

    def __call__(self, logits: dict[str, torch.Tensor], targets: dict[str, torch.Tensor],
                 step: int = 0, unlabeled: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``step`` and ``unlabeled`` are accepted for interface stability (the method may
        schedule or switch terms with them); the baseline objective ignores both."""
        cw = self.change_class_weight
        if cw is not None:
            cw = cw.to(logits["change"].device)
        set1, set2 = targets.get("set1"), targets.get("set2")
        bits1, bits2 = targets.get("bits1"), targets.get("bits2")
        pw = targets.get("weight")
        parts: dict[str, torch.Tensor] = {
            "sem1": masked_ce(logits["sem1"], targets["sem1"], set_target=set1, pixel_weight=pw, set_bits=bits1),
            "sem2": masked_ce(logits["sem2"], targets["sem2"], set_target=set2, pixel_weight=pw, set_bits=bits2),
            "change": masked_ce(logits["change"], targets["change"], weight=cw,
                                balance=self.change_balance, pixel_weight=pw),
        }
        if self.lambda_sc > 0:
            p1 = torch.softmax(logits["sem1"].float(), 1)
            p2 = torch.softmax(logits["sem2"].float(), 1)
            parts["sc"] = sc_loss(p1, p2, targets["change"], pixel_weight=pw)
        total = self.sem_weight * (parts["sem1"] + parts["sem2"]) + parts["change"]
        if "sc" in parts:
            total = total + self.lambda_sc * parts["sc"]
        return total, parts


__all__ = ["SCDCriterion"]
