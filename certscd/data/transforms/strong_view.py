"""On-GPU strong view for unlabeled pairs.

Input: the WEAK view (what the teacher saw) and the pseudo-label maps the
teacher produced on it. Output: the student's strong view, with the maps moved
consistently:

  1. photometric perturbation, INDEPENDENT per date;
  2. one D4 transform per sample, IDENTICAL for both dates and every map;
  3. CutMix with ONE box per sample shared by both dates and all maps.

All label-like maps are integer and ignore-coded, so steps 2-3 are exact.
"""

from __future__ import annotations

import random

import torch

from certscd.data.transforms.cutmix import paired_cutmix
from certscd.data.transforms.photometric import photometric_one


def _d4(t: torch.Tensor, hflip: bool, vflip: bool, k: int) -> torch.Tensor:
    if hflip:
        t = torch.flip(t, dims=[-1])
    if vflip:
        t = torch.flip(t, dims=[-2])
    if k:
        t = torch.rot90(t, k, dims=(-2, -1))
    return t


def make_strong_view(
    img_t1: torch.Tensor,
    img_t2: torch.Tensor,
    maps: dict[str, torch.Tensor],
    *,
    strength: float = 0.4,
    p_blur: float = 0.5,
    p_photometric: float = 0.8,
    geometric: bool = True,
    cutmix_p: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return (strong_t1, strong_t2, maps), the maps transformed consistently."""
    n = img_t1.shape[0]
    kw = dict(brightness=strength, contrast=strength, color=strength, p_blur=p_blur)
    s1, s2 = [], []
    out_maps: dict[str, list] = {k: [] for k in maps}
    for i in range(n):
        a, b = img_t1[i], img_t2[i]
        if random.random() < p_photometric:
            a = photometric_one(a, **kw)
        if random.random() < p_photometric:
            b = photometric_one(b, **kw)
        hf = vf = False
        k = 0
        if geometric:
            hf, vf, k = random.random() < 0.5, random.random() < 0.5, random.randint(0, 3)
        s1.append(_d4(a, hf, vf, k))
        s2.append(_d4(b, hf, vf, k))
        for key, v in maps.items():
            out_maps[key].append(_d4(v[i], hf, vf, k))
    st1 = torch.stack(s1).contiguous()
    st2 = torch.stack(s2).contiguous()
    new_maps = {k: torch.stack(v).contiguous() for k, v in out_maps.items()}
    if cutmix_p > 0 and n > 1:
        mixed = paired_cutmix({"img_t1": st1, "img_t2": st2, **new_maps}, p_apply=cutmix_p)
        st1, st2 = mixed.pop("img_t1"), mixed.pop("img_t2")
        new_maps = mixed
    return st1, st2, new_maps


__all__ = ["make_strong_view"]
