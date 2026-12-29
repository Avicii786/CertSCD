"""Independent per-date photometric augmentation.

Used in the semi-supervised STRONG view, and optionally
on labeled pairs (``labeled_photometric``, off by default). Applied
INDEPENDENTLY to T1 and T2: it imitates radiometric differences between
acquisitions, which real changes must be robust to. Photometric ops never move
pixels, so the spatial correspondence between dates and labels is untouched.

Operates on already-normalised tensors (C, H, W): contrast = scale, brightness =
shift, colour = per-channel scale, plus an occasional Gaussian blur.
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def _rand(a: float, b: float) -> float:
    return a + (b - a) * random.random()


def _gaussian_blur(img: torch.Tensor, sigma: float, ksize: int = 5) -> torch.Tensor:
    c = img.shape[0]
    ax = torch.arange(ksize, device=img.device, dtype=img.dtype) - (ksize - 1) / 2
    k1 = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    kernel = (k1[:, None] * k1[None, :]).expand(c, 1, ksize, ksize)
    return F.conv2d(img.unsqueeze(0), kernel, padding=ksize // 2, groups=c).squeeze(0)


def photometric_one(
    img: torch.Tensor,
    *,
    brightness: float = 0.2,
    contrast: float = 0.2,
    color: float = 0.2,
    p_blur: float = 0.3,
    blur_sigma: tuple[float, float] = (0.1, 1.5),
) -> torch.Tensor:
    """Random photometric perturbation of ONE normalised image (C, H, W)."""
    c = img.shape[0]
    out = img
    if contrast > 0:
        out = out * _rand(1 - contrast, 1 + contrast)
    if brightness > 0:
        out = out + _rand(-brightness, brightness)
    if color > 0:
        scale = torch.tensor([_rand(1 - color, 1 + color) for _ in range(c)],
                             device=img.device, dtype=img.dtype).view(c, 1, 1)
        out = out * scale
    if p_blur > 0 and random.random() < p_blur:
        out = _gaussian_blur(out, sigma=_rand(*blur_sigma))
    return out


class IndependentPhotometric:
    """Each date gets its OWN random photometric transform."""

    def __init__(self, *, brightness: float = 0.2, contrast: float = 0.2, color: float = 0.2,
                 p_blur: float = 0.3, p_apply: float = 0.8) -> None:
        self.kw = dict(brightness=brightness, contrast=contrast, color=color, p_blur=p_blur)
        self.p_apply = p_apply

    def __call__(self, img_t1: torch.Tensor, img_t2: torch.Tensor):
        if random.random() < self.p_apply:
            img_t1 = photometric_one(img_t1, **self.kw)
        if random.random() < self.p_apply:
            img_t2 = photometric_one(img_t2, **self.kw)
        return img_t1, img_t2


__all__ = ["photometric_one", "IndependentPhotometric"]
