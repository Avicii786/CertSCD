"""scripts/vlm_cache.py: --long-side (SegEarth-OV's Resize(scale=(448, 448), keep_ratio=True)) and the guard
against mixing caches made with different teacher settings. A stand-in model, no SegEarth-OV needed."""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import vlm_cache as vc  # noqa: E402


class FakeTeacher:
    """predict -> postprocess_result(logits), with logits computed from the input it receives."""

    def __init__(self):
        self.seen = []

    def postprocess_result(self, seg_logits, data_samples):
        return seg_logits

    def predict(self, img, data_samples=None):
        self.seen.append(tuple(img.shape[-2:]))
        return self.postprocess_result(torch.stack([img[0, 0], -img[0, 0], img[0, 1]])[None], data_samples)


def test_long_side_size_matches_mmcv_rounding():
    assert vc.long_side_size(256, 256, 448) == (448, 448)
    assert vc.long_side_size(512, 512, 448) == (448, 448)
    assert vc.long_side_size(1024, 1024, 448) == (448, 448)
    assert vc.long_side_size(2160, 3840, 448) == (252, 448)      # UAVid-size image, keep ratio


def test_teacher_sees_448_and_logits_come_back_at_native_size():
    ramp = torch.linspace(0, 1, 256)
    x = torch.stack([ramp[:, None].expand(256, 256), ramp[None, :].expand(256, 256), torch.zeros(256, 256)])[None]
    m = FakeTeacher()
    lg = vc.teacher_logits(m, x, 448)
    assert m.seen == [(448, 448)] and lg.shape == (3, 256, 256)
    native = vc.teacher_logits(m, x, 0)
    assert m.seen[-1] == (256, 256)
    assert torch.equal(native, torch.stack([x[0, 0], -x[0, 0], x[0, 1]]))     # 0 = unchanged behaviour
    assert (lg - native).abs()[:, 2:-2, 2:-2].max() < 0.01                    # smooth input: up and back is close


def test_settings_clash(tmp_path):
    new = {"clip_type": "CLIP", "vit_type": "ViT-B/16", "cls_token_lambda": -0.3, "logit_scale": 50.0,
           "slide_crop": 224, "slide_stride": 112, "long_side": 448, "synonyms": "sum", "names": "a\nb\n",
           "dataset": "jl1", "featup_ckpt": "/x/weights/xclip_jbu_one_million_aid.ckpt"}
    meta = tmp_path / "meta.json"
    assert vc.settings_clash(meta, new) == ""                                 # no cache yet
    old = {k: v for k, v in new.items() if k != "long_side"}                  # a cache made before --long-side
    old["featup_ckpt"] = "/mnt/c/other/path/xclip_jbu_one_million_aid.ckpt"   # same checkpoint, other path
    meta.write_text(json.dumps(old))
    assert "long_side: 0 -> 448" in vc.settings_clash(meta, new)
    assert vc.settings_clash(meta, {**new, "long_side": 0}) == ""
    assert "names" in vc.settings_clash(meta, {**new, "long_side": 0, "names": "c\n"})
