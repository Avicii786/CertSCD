"""Merge the VLM teacher's certification into the network teacher's pseudo-labels.

Inputs per unlabeled pixel: the network teacher's pseudo-labels (B1 rule) and the certification
maps of scripts/certify_pairs.py: certification code (0 none, 1 certified change, 2 certified
no-change) and the calibrated class-set bitmask of each date.

  network teacher          VLM certification       merged pseudo-label
  -----------------------  ----------------------  --------------------------------------------------
  confident "changed"      certified no-change     ignored            (only with nochange_veto)
  confident "changed"      otherwise               changed; per date the teacher's class, unless it is
                                                   outside the VLM class set (class_check): then, as
                                                   where the teacher has no class, the VLM set is used
                                                   (single class -> label, several -> set target)
  no change label          certified change        changed; classes from the VLM class sets
  confident "unchanged"    certified change        ignored (conflict)
  otherwise                -                       the network teacher's labels

The VLM adds changes where the teacher is silent and vetoes the teacher where calibrated evidence
contradicts it; it never forces a label against a confident teacher. A class set holding every
class carries no information and is not used.

Ablation switches (all on = the method): ``add`` (certified changes where the teacher is silent),
``veto`` (certified change against the teacher's "unchanged" -> ignored), ``class_targets``: "sets"
(VLM class sets: one class -> label, several -> set target), "singletons" (one-class sets only, no
set-valued targets), "none" (no VLM class information).

``merge_certified`` returns the merged labels and statistics: fractions of all pixels (vlm_added,
vlm_conflict, vlm_sets, vlm_nochange_veto, vlm_class_veto), plus masks under keys starting with
"_" (the vetoed pixels and the teacher's original classes) for the pseudo-label monitor.
"""

from __future__ import annotations

import torch

from certscd.constants import IGNORE_INDEX
from certscd.pseudo.labels import PseudoLabels


def decode_bits(bits: torch.Tensor, n_cls: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bitmask (B,H,W) -> (informative, single, cls): a usable set (non-empty, not all classes),
    whether it holds exactly one class, and that class (valid where single). Padding is 0 (no set);
    values >= 2**N (e.g. an old IGNORE fill of 255 with N <= 7) are not sets either. From N = 8 on,
    255 is a real set, so it is not tested for."""
    b = bits.long()
    full = (1 << n_cls) - 1
    informative = (b > 0) & (b < full)
    single = informative & ((b & (b - 1)) == 0)
    cls = torch.zeros_like(b)
    for c in range(n_cls):
        cls = torch.where(b == (1 << c), torch.full_like(b, c), cls)
    return informative, single, cls


def in_set(bits: torch.Tensor, cls: torch.Tensor, n_cls: int) -> torch.Tensor:
    """Whether class ``cls`` (0..N-1; other values -> False) is in the bitmask set ``bits``."""
    c = cls.long()
    ok = (c >= 0) & (c < n_cls)
    return ok & (((bits.long() >> c.clamp(0, n_cls - 1)) & 1) == 1)


CLASS_TARGETS = ("sets", "singletons", "none")


@torch.no_grad()
def merge_certified(pl: PseudoLabels, cert: torch.Tensor, bits1: torch.Tensor, bits2: torch.Tensor,
                    n_cls: int, *, class_check: bool = False, nochange_veto: bool = False,
                    add: bool = True, veto: bool = True,
                    class_targets: str = "sets") -> tuple[PseudoLabels, dict[str, torch.Tensor]]:
    if class_targets not in CLASS_TARGETS:
        raise ValueError(f"class_targets must be one of {CLASS_TARGETS}")
    code = cert.long()
    cert_change, cert_nochange = code == 1, code == 2
    change, sem1, sem2 = pl.change.clone(), pl.sem1.clone(), pl.sem2.clone()
    teacher_sem = (pl.sem1, pl.sem2)
    none = torch.zeros_like(cert_change)
    conflict = cert_change & (change == 0) if veto else none
    nc_veto = cert_nochange & (change == 1) if nochange_veto else none
    added = cert_change & (change == IGNORE_INDEX) if add else none
    drop = conflict | nc_veto
    for m in (change, sem1, sem2):
        m[drop] = IGNORE_INDEX
    change[added] = 1
    changed = change == 1
    out_bits, class_veto = [], []
    for sem, bits in ((sem1, bits1), (sem2, bits2)):
        informative, single, cls = decode_bits(bits, n_cls)
        veto = torch.zeros_like(changed)
        if class_check:                       # a teacher class outside the calibrated VLM set
            veto = changed & (sem != IGNORE_INDEX) & informative & ~in_set(bits, sem, n_cls)
            sem[veto] = IGNORE_INDEX
        use = informative if class_targets != "none" else torch.zeros_like(informative)
        need = changed & (sem == IGNORE_INDEX) & use               # changed pixel without a class label
        sem[need & single] = cls[need & single]
        multi = need & ~single if class_targets == "sets" else torch.zeros_like(need)
        out_bits.append(torch.where(multi, bits.long(), torch.zeros_like(bits.long())))
        class_veto.append(veto)
    sets = []
    for st, veto in zip((pl.set1, pl.set2), class_veto):          # two-class sets of the class_sets ablation
        if st is not None:
            st = st.clone()
            st[drop | veto] = IGNORE_INDEX
        sets.append(st)
    stats = {"vlm_added": added.float().mean(), "vlm_conflict": conflict.float().mean(),
             "vlm_sets": ((out_bits[0] > 0) | (out_bits[1] > 0)).float().mean(),
             "vlm_nochange_veto": nc_veto.float().mean(),
             "vlm_class_veto": (class_veto[0] | class_veto[1]).float().mean(),
             "_nochange_veto": nc_veto, "_class_veto1": class_veto[0], "_class_veto2": class_veto[1],
             "_teacher_sem1": teacher_sem[0], "_teacher_sem2": teacher_sem[1]}
    merged = PseudoLabels(change, sem1, sem2, sets[0], sets[1], pl.weight, bits1=out_bits[0], bits2=out_bits[1])
    return merged, stats


__all__ = ["CLASS_TARGETS", "decode_bits", "in_set", "merge_certified"]
