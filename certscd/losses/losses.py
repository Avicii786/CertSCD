"""Losses for softmax heads. All computed in float32, all ignore-aware.

  * masked_ce : cross-entropy (semantic heads and change head). Optional:
      - ``balance`` = (w_unchanged, w_changed): per-class means, the change loss of
        Bi-SRNet / SCanNet (0.75, 0.25);
      - ``set_target``: second class of a two-class SET label {target, set_target}
        (IGNORE_INDEX = single-class label); the loss is -log(p_a + p_b);
      - ``set_bits``: class-set bitmask targets of any size on pixels without a single-class
        target (e.g. the VLM teacher's calibrated sets); the loss is -log(sum_{c in S} p_c);
      - ``pixel_weight``: (B,H,W) multiplier of each pixel's loss before the reduction.
  * sc_loss   : semantic consistency loss of Bi-SRNet (cosine embedding on class
                probabilities: pull together on unchanged, push apart on changed).

A mean over zero valid pixels returns 0 (never NaN), so batches whose pseudo-labels are
all rejected are safe.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from certscd.constants import IGNORE_INDEX


def _masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    v = valid.float()
    return (x * v).sum() / v.sum().clamp(min=1.0)


def balanced_mean(loss: torch.Tensor, target: torch.Tensor, balance) -> torch.Tensor:
    """sum_k balance[k] * (mean loss over valid pixels of class k); an absent class adds 0.

    With balance = (0.75, 0.25) for (unchanged, changed) this is the change loss of Bi-SRNet /
    SCanNet (weighted_BCE_logits): each class is averaged on its own, so the minority class
    is not swamped by the majority.
    """
    valid = target != IGNORE_INDEX
    out = loss.new_zeros(())
    for k, w in enumerate(balance):
        m = (valid & (target == k)).float()
        out = out + w * (loss * m).sum() / m.sum().clamp(min=1.0)
    return out


def _set_members(target: torch.Tensor, set_target: torch.Tensor | None, k: int) -> torch.Tensor:
    """(B, K, H, W) 0/1 membership of the target class set; IGNORE target -> class 0 (masked later)."""
    t = torch.where(target != IGNORE_INDEX, target, torch.zeros_like(target))
    member = F.one_hot(t, k).permute(0, 3, 1, 2)
    if set_target is not None:
        is_set = (set_target != IGNORE_INDEX) & (target != IGNORE_INDEX)
        t2 = torch.where(is_set, set_target, t)
        member = (member + F.one_hot(t2, k).permute(0, 3, 1, 2)).clamp(max=1)
    return member


def _apply_pixel_weight(loss: torch.Tensor, pixel_weight: torch.Tensor | None) -> torch.Tensor:
    return loss if pixel_weight is None else loss * pixel_weight.to(loss.dtype)


def _decode_set_bits(set_bits: torch.Tensor, k: int, single: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(B,H,W) class-set bitmask -> ((B,K,H,W) membership, (B,H,W) pixels with a usable set), or None.

    A set is used only where there is no single-class target, and only if it is informative: not
    empty and not all K classes (values >= 2**K, such as an IGNORE fill with K <= 7, are no sets;
    from K = 8 on, 255 is a real set and is used)."""
    b = set_bits.long()
    has = (b > 0) & (b < (1 << k) - 1) & ~single
    if not bool(has.any()):
        return None
    member = ((b.unsqueeze(1) >> torch.arange(k, device=b.device).view(1, k, 1, 1)) & 1).bool()
    return member & has.unsqueeze(1), has


def masked_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None,
              balance=None, set_target: torch.Tensor | None = None,
              pixel_weight: torch.Tensor | None = None, set_bits: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy on single-class targets, generalised to set-valued targets: the loss of a pixel
    whose target is a class set S is -log(sum_{c in S} p_c) (= cross-entropy when S has one class).

    set_target: second class of a two-class set {target, set_target} (IGNORE_INDEX = none).
    set_bits:   class-set bitmask (bit c = class c) on pixels WITHOUT a single-class target.
    """
    k = logits.shape[1]
    single = target != IGNORE_INDEX
    bits = _decode_set_bits(set_bits, k, single) if set_bits is not None else None
    valid = single if bits is None else (single | bits[1])
    if not valid.any():
        return logits.float().sum() * 0.0
    two_class = set_target is not None and bool(((set_target != IGNORE_INDEX) & single).any())
    if two_class or bits is not None:
        if weight is not None:
            raise ValueError("set targets are not combined with class weights")
        if balance is not None and bits is not None:
            raise ValueError("set-valued targets are not combined with a balanced loss")
        logp = torch.log_softmax(logits.float(), 1)
        member = _set_members(target, set_target, k).bool() & single.unsqueeze(1)
        if bits is not None:
            member = member | bits[0]
        member[:, 0] |= ~valid                       # dummy member on unused pixels: no -inf in the graph
        loss = -torch.logsumexp(logp.masked_fill(~member, float("-inf")), dim=1)   # -log sum_{k in set} p_k
        loss = _apply_pixel_weight(torch.where(valid, loss, torch.zeros_like(loss)), pixel_weight)
        if balance is not None:
            return balanced_mean(loss, target, balance)
        return _masked_mean(loss, valid)
    loss = F.cross_entropy(logits.float(), target, weight=weight, ignore_index=IGNORE_INDEX,
                           reduction="none")
    loss = _apply_pixel_weight(loss, pixel_weight)
    if balance is not None:
        return balanced_mean(loss, target, balance)
    if weight is not None:   # weighted mean, as F.cross_entropy(reduction="mean") does
        w = weight[target.clamp(max=logits.shape[1] - 1)] * valid.float()
        return loss.sum() / w.sum().clamp(min=1e-8)
    return _masked_mean(loss, valid)


def sc_loss(p1: torch.Tensor, p2: torch.Tensor, change: torch.Tensor, margin: float = 0.0,
            pixel_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Bi-SRNet semantic consistency loss (CosineEmbeddingLoss on class probabilities).

    unchanged: 1 - cos(p1, p2); changed: max(0, cos(p1, p2) - margin).
    """
    valid = change != IGNORE_INDEX
    if not valid.any():
        return p1.sum() * 0.0
    cos = F.cosine_similarity(p1.float(), p2.float(), dim=1, eps=1e-8)
    loss = torch.where(change == 1, (cos - margin).clamp(min=0.0), 1.0 - cos)
    return _masked_mean(_apply_pixel_weight(loss, pixel_weight), valid)


__all__ = ["balanced_mean", "masked_ce", "sc_loss"]
