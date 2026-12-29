"""Baseline pseudo-label rules for softmax heads.

  rule                  scores                                       selection
  --------------------  -------------------------------------------  -------------------------------
  softmax_perhead (B1)  per-head softmax probabilities               each head thresholded at tau
                        (FixMatch-style)                             (UniMatch-SCD with the streams)
  softmax_consistency   the same                                     B1 + hard consistency filter:
  (B2)                                                               drop pixels whose triplet is
                                                                     impossible in the frame

One selection procedure (``select_pseudo_labels``):
  1. "changed" if p(changed) >= tau; "unchanged" if p(unchanged) >= tau (and not changed);
  2. class labels only on accepted-changed pixels (annotation format of SECOND and
     JL1: land cover is labelled on changed pixels only), each date where its
     top-1 probability reaches tau;
  3. ``class_sets``: on an accepted-changed pixel, a date whose top-1 misses tau gets the
     two-class SET label {top-1, top-2} when p(top-1) + p(top-2) >= tau
     (ablation "B1 + sets"; the loss is -log(p_a + p_b));
  4. B2 only: drop inconsistent triplets (labels/frames: ``inconsistent_mask``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from certscd.constants import IGNORE_INDEX
from certscd.pseudo.labels import PseudoLabels, check_frame, inconsistent_mask

RULES = ("softmax_perhead", "softmax_consistency")


@dataclass
class RuleScores:
    changed: torch.Tensor     # (B,H,W) score of "the pixel changed"
    unchanged: torch.Tensor   # (B,H,W) score of "the pixel did not change"
    from_: torch.Tensor       # (B,N,H,W) score of each class at t1
    to: torch.Tensor          # (B,N,H,W) score of each class at t2


def check_rule(rule: str) -> None:
    if rule not in RULES:
        raise ValueError(f"unknown pseudo-label rule {rule!r}; choose from {RULES}")


@torch.no_grad()
def compute_scores(logits: dict[str, torch.Tensor]) -> RuleScores:
    """Per-head softmax probabilities (float32)."""
    p1 = torch.softmax(logits["sem1"].float(), 1)
    p2 = torch.softmax(logits["sem2"].float(), 1)
    pc = torch.softmax(logits["change"].float(), 1)
    return RuleScores(pc[:, 1], pc[:, 0], p1, p2)


@torch.no_grad()
def select_pseudo_labels(scores: RuleScores, tau: float, *, drop_inconsistent: bool = False,
                         frame: str = "general", class_sets: bool = False) -> PseudoLabels:
    changed = scores.changed >= tau
    unchanged = (scores.unchanged >= tau) & ~changed
    change = torch.full_like(changed, IGNORE_INDEX, dtype=torch.long)
    change[changed] = 1
    change[unchanged] = 0

    v1, k1 = scores.from_.topk(2, dim=1)
    v2, k2 = scores.to.topk(2, dim=1)
    s1, i_hat = v1[:, 0], k1[:, 0]
    s2, j_hat = v2[:, 0], k2[:, 0]
    acc1 = changed & (s1 >= tau)
    acc2 = changed & (s2 >= tau)
    set1 = set2 = None
    if class_sets:   # two-class set label where no single class reaches tau but the best pair does
        pair1 = changed & ~acc1 & (v1.sum(1) >= tau)
        pair2 = changed & ~acc2 & (v2.sum(1) >= tau)
        ign = torch.full_like(i_hat, IGNORE_INDEX)
        set1 = torch.where(pair1, k1[:, 1], ign)
        set2 = torch.where(pair2, k2[:, 1], ign)
        acc1, acc2 = acc1 | pair1, acc2 | pair2
    sem1 = torch.where(acc1, i_hat, torch.full_like(i_hat, IGNORE_INDEX))
    sem2 = torch.where(acc2, j_hat, torch.full_like(j_hat, IGNORE_INDEX))
    if drop_inconsistent:
        # B2: the triplet formed by the accepted change label and the class predictions that pass
        # tau (whether or not they become labels) must be possible in the frame; else drop the pixel
        pass1 = torch.where(s1 >= tau, i_hat, torch.full_like(i_hat, IGNORE_INDEX))
        pass2 = torch.where(s2 >= tau, j_hat, torch.full_like(j_hat, IGNORE_INDEX))
        bad = inconsistent_mask(change, pass1, pass2, frame)
        change[bad] = IGNORE_INDEX
        sem1[bad] = IGNORE_INDEX
        sem2[bad] = IGNORE_INDEX
        if set1 is not None:
            set1[bad] = IGNORE_INDEX
            set2[bad] = IGNORE_INDEX
    return PseudoLabels(change, sem1, sem2, set1, set2)


@torch.no_grad()
def make_pseudo_labels(rule: str, logits: dict[str, torch.Tensor], tau: float, *,
                       frame: str = "general", class_sets: bool = False):
    """Scores + selection in one call. Returns (PseudoLabels, RuleScores)."""
    check_rule(rule)
    check_frame(frame)
    scores = compute_scores(logits)
    pl = select_pseudo_labels(scores, tau, drop_inconsistent=(rule == "softmax_consistency"),
                              frame=frame, class_sets=class_sets)
    return pl, scores


@torch.no_grad()
def pseudo_label_stats(pl: PseudoLabels, frame: str = "general") -> dict[str, float]:
    """Acceptance as fractions of ALL pixels (accept_sem* count single-class and set labels);
    the "of_full" rates are fractions of the pixels that received a full single-class triplet
    (change + both classes). With set labels, accept_set* give the set-label fractions."""
    n = pl.change.numel()
    changed = pl.change == 1
    s1, s2 = pl.single(1), pl.single(2)
    full = (s1 != IGNORE_INDEX) & (s2 != IGNORE_INDEX) & (pl.change != IGNORE_INDEX)
    n_full = max(full.sum().item(), 1)
    out = {
        "accept_changed": changed.sum().item() / n,
        "accept_unchanged": (pl.change == 0).sum().item() / n,
        "accept_sem1": (pl.sem1 != IGNORE_INDEX).sum().item() / n,
        "accept_sem2": (pl.sem2 != IGNORE_INDEX).sum().item() / n,
        "same_class_change_of_full": (full & changed & (s1 == s2)).sum().item() / n_full,
        "inconsistent_of_full": inconsistent_mask(pl.change, s1, s2, frame).sum().item() / n_full,
    }
    if pl.set1 is not None:
        out["accept_set1"] = (pl.set1 != IGNORE_INDEX).sum().item() / n
        out["accept_set2"] = (pl.set2 != IGNORE_INDEX).sum().item() / n
    return out


__all__ = ["RULES", "RuleScores", "check_rule", "compute_scores", "select_pseudo_labels",
           "make_pseudo_labels", "pseudo_label_stats"]
