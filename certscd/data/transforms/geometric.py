"""Bi-temporal geometric augmentation, applied JOINTLY to both dates and all maps.

Rule: geometry is shared by both dates and every label map, otherwise the pixel
correspondence that defines change is destroyed.

  * ``BiTemporalGeometric``: random D4 transform (flips + 90-degree rotations);
  * ``RandomScaleCrop``: joint rescale then crop / pad (height and width handled
    independently);
  * ``JointRandomCrop``: training on crops (compute budget on one GPU);
  * ``build_train_transform`` / ``build_weak_transform`` take explicit arguments (LightningCLI).
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn.functional as F

from certscd.constants import IGNORE_INDEX, VLM_BITS_KEYS, VLM_KEYS

# Spatial maps transformed together (H, W are the last two dims).
SPATIAL_KEYS = ("img_t1", "img_t2", "label_t1", "label_t2", "change", *VLM_KEYS)


class BiTemporalGeometric:
    """Random dihedral (D4) transform: flips + 90-degree rotation, exact on labels."""

    def __init__(self, *, hflip: bool = True, vflip: bool = True, rot90: bool = True,
                 p_flip: float = 0.5) -> None:
        self.hflip, self.vflip, self.rot90, self.p_flip = hflip, vflip, rot90, p_flip

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        do_h = self.hflip and random.random() < self.p_flip
        do_v = self.vflip and random.random() < self.p_flip
        k = random.randint(0, 3) if self.rot90 else 0
        if not (do_h or do_v or k):
            return sample
        for key in SPATIAL_KEYS:
            x = sample.get(key)
            if not torch.is_tensor(x):
                continue
            if do_h:
                x = torch.flip(x, dims=[-1])
            if do_v:
                x = torch.flip(x, dims=[-2])
            if k:
                x = torch.rot90(x, k, dims=[-2, -1])
            sample[key] = x.contiguous()
        return sample


class RandomScaleCrop:
    """Joint random rescale, then crop (zoom in) or pad (zoom out) back to H x W.

    One (scale, offset) per sample, applied to both dates and all label maps.
    Images: bilinear. Labels: nearest. Padding of label maps is IGNORE_INDEX
    (padding carries no label; 0 would fabricate "unchanged"); padding of the VLM class-set
    bitmasks is 0 (no set), since from 8 classes on 255 is a real set. Up to 8 classes both
    fills mean "no usable set" (pseudo/merge.py, losses/losses.py), so nothing changes there.
    """

    def __init__(self, *, scale_min: float = 0.75, scale_max: float = 1.25, p: float = 0.5) -> None:
        if not 0 < scale_min <= scale_max:
            raise ValueError("need 0 < scale_min <= scale_max")
        self.scale_min, self.scale_max, self.p = scale_min, scale_max, p

    @staticmethod
    def _offsets(src: int, dst: int) -> tuple[int, int]:
        """(crop_start, pad_start) along one axis."""
        if src >= dst:
            return random.randint(0, src - dst), 0
        return 0, random.randint(0, dst - src)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if random.random() >= self.p:
            return sample
        img = sample.get("img_t1")
        if not torch.is_tensor(img):
            return sample
        H, W = img.shape[-2:]
        scale = random.uniform(self.scale_min, self.scale_max)
        sh, sw = max(1, round(H * scale)), max(1, round(W * scale))
        crop_y, pad_y = self._offsets(sh, H)
        crop_x, pad_x = self._offsets(sw, W)
        for key in SPATIAL_KEYS:
            x = sample.get(key)
            if not torch.is_tensor(x):
                continue
            is_label = not x.is_floating_point()
            t = (x.unsqueeze(0) if x.dim() == 3 else x[None, None]).float()
            if is_label:
                t = F.interpolate(t, size=(sh, sw), mode="nearest")
            else:
                t = F.interpolate(t, size=(sh, sw), mode="bilinear", align_corners=False)
            t = t[..., crop_y:crop_y + min(sh, H), crop_x:crop_x + min(sw, W)]
            if sh < H or sw < W:
                fill = 0.0 if (not is_label or key in VLM_BITS_KEYS) else float(IGNORE_INDEX)
                out = torch.full((t.shape[0], t.shape[1], H, W), fill, dtype=t.dtype)
                out[..., pad_y:pad_y + t.shape[-2], pad_x:pad_x + t.shape[-1]] = t
                t = out
            t = t.squeeze(0) if x.dim() == 3 else t[0, 0]
            sample[key] = (t.round().to(x.dtype) if is_label else t).contiguous()
        return sample


class JointRandomCrop:
    """Crop the same random window from both dates and all maps."""

    def __init__(self, size: int) -> None:
        if size % 32 != 0:
            raise ValueError(f"train crop {size} must be divisible by 32 (ResNet stride)")
        self.size = size

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        img = sample["img_t1"]
        H, W = img.shape[-2:]
        s = self.size
        if s > H or s > W:
            raise ValueError(f"train crop {s} larger than image {(H, W)}")
        top, left = random.randint(0, H - s), random.randint(0, W - s)
        for key in SPATIAL_KEYS:
            x = sample.get(key)
            if torch.is_tensor(x):
                sample[key] = x[..., top:top + s, left:left + s].contiguous()
        return sample


class Compose:
    def __init__(self, transforms) -> None:
        self.transforms = [t for t in transforms if t is not None]

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


class LabeledPhotometric:
    """Optional INDEPENDENT per-date photometric jitter on labeled pairs (off by default)."""

    def __init__(self, photometric) -> None:
        self.photometric = photometric

    def __call__(self, sample):
        sample["img_t1"], sample["img_t2"] = self.photometric(sample["img_t1"], sample["img_t2"])
        return sample


def build_train_transform(
    *,
    hflip: bool = True,
    vflip: bool = True,
    rot90: bool = True,
    p_flip: float = 0.5,
    scale_crop: bool = True,
    scale_min: float = 0.75,
    scale_max: float = 1.25,
    scale_crop_p: float = 0.5,
    train_crop: int | None = None,
    labeled_photometric: bool = False,
    photometric_kwargs: dict | None = None,
):
    """Labeled-pair training transform: D4 -> [scale-crop] -> [crop] -> [photometric]."""
    ts: list = [BiTemporalGeometric(hflip=hflip, vflip=vflip, rot90=rot90, p_flip=p_flip)]
    if scale_crop:
        ts.append(RandomScaleCrop(scale_min=scale_min, scale_max=scale_max, p=scale_crop_p))
    if train_crop:
        ts.append(JointRandomCrop(train_crop))
    if labeled_photometric:
        from certscd.data.transforms.photometric import IndependentPhotometric
        ts.append(LabeledPhotometric(IndependentPhotometric(**(photometric_kwargs or {}))))
    return Compose(ts)


def build_weak_transform(*, hflip: bool = True, vflip: bool = True, rot90: bool = True,
                         p_flip: float = 0.5, train_crop: int | None = None):
    """Unlabeled weak view: shared D4 (+ shared crop). The strong view is built on the GPU."""
    ts: list = [BiTemporalGeometric(hflip=hflip, vflip=vflip, rot90=rot90, p_flip=p_flip)]
    if train_crop:
        ts.append(JointRandomCrop(train_crop))
    return Compose(ts)


__all__ = ["SPATIAL_KEYS", "BiTemporalGeometric", "RandomScaleCrop", "JointRandomCrop",
           "Compose", "LabeledPhotometric", "build_train_transform", "build_weak_transform"]
