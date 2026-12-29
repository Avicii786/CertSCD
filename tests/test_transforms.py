"""Bi-temporal augmentation keeps both dates and all maps aligned."""

import random

import torch

from certscd.constants import IGNORE_INDEX
from certscd.data.transforms import (
    BiTemporalGeometric,
    JointRandomCrop,
    RandomScaleCrop,
    make_strong_view,
    paired_cutmix,
)


def coded_sample(h=32, w=32):
    """Every map encodes the pixel position, so any misalignment is detectable (offset avoids 255)."""
    pos = torch.arange(h * w).reshape(h, w) + 300
    img = torch.stack([pos.float(), pos.float() * 2, pos.float() * 3])
    return {"img_t1": img.clone(), "img_t2": img.clone() + 1.0, "label_t1": pos.clone(),
            "label_t2": pos.clone(), "change": pos.clone(), "name": "x"}


def test_d4_is_joint():
    random.seed(0)
    t = BiTemporalGeometric()
    for _ in range(20):
        s = t(coded_sample())
        assert torch.equal(s["img_t1"][0].long(), s["label_t1"])
        assert torch.equal(s["img_t2"][0] - 1, s["img_t1"][0])
        assert torch.equal(s["label_t1"], s["label_t2"]) and torch.equal(s["label_t1"], s["change"])


def test_scale_crop_is_joint_and_pads_with_ignore():
    random.seed(1)
    t = RandomScaleCrop(scale_min=0.5, scale_max=1.5, p=1.0)
    saw_pad = False
    for _ in range(20):
        s = t(coded_sample())
        assert torch.equal(s["label_t1"], s["label_t2"]) and torch.equal(s["label_t1"], s["change"])
        pad = s["label_t1"] == IGNORE_INDEX
        saw_pad |= bool(pad.any())
        assert s["img_t1"].shape == (3, 32, 32)
    assert saw_pad


def test_joint_crop():
    random.seed(2)
    s = JointRandomCrop(32)({k: (torch.cat([v, v], -1) if torch.is_tensor(v) else v)
                             for k, v in coded_sample(32, 32).items()})
    assert s["img_t1"].shape[-1] == 32 and torch.equal(s["img_t1"][0].long(), s["label_t1"])


def test_paired_cutmix_shares_one_box():
    n = 4
    maps = {"img_t1": torch.arange(n).float().view(n, 1, 1, 1).expand(n, 3, 16, 16).clone(),
            "img_t2": torch.arange(n).float().view(n, 1, 1, 1).expand(n, 3, 16, 16).clone() + 10,
            "change": torch.arange(n).view(n, 1, 1).expand(n, 16, 16).clone()}
    torch.manual_seed(0)
    out, boxes = paired_cutmix(maps, p_apply=1.0, return_boxes=True)
    assert boxes
    for i in range(n):
        src = out["img_t1"][i, 0].long()
        assert torch.equal(src, out["change"][i])
        assert torch.equal(out["img_t2"][i, 0] - 10, out["img_t1"][i, 0])


def test_strong_view_moves_maps_with_images():
    random.seed(3)
    torch.manual_seed(3)
    n, h = 4, 16
    pos = torch.arange(h * h).reshape(h, h)
    x1 = torch.stack([pos.float()] * 3)[None].repeat(n, 1, 1, 1) + torch.arange(n).view(n, 1, 1, 1) * 1000
    maps = {"change": x1[:, 0].long(), "sem1": x1[:, 0].long()}
    s1, s2, m = make_strong_view(x1.clone(), x1.clone(), maps, p_photometric=0.0, cutmix_p=1.0)
    assert torch.equal(s1[:, 0].long(), m["change"]) and torch.equal(s2[:, 0].long(), m["sem1"])
