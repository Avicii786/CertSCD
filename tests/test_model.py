"""Encoder weight loading (strict) and network output shapes."""

import pytest
import torch
from safetensors.torch import save_file

from certscd.models import ResNet34Encoder, SCDNet, load_resnet34_weights


def _fake_weights(tmp_path, *, counters=True, fc=True, rename=None):
    sd = {k: v.clone() for k, v in ResNet34Encoder().state_dict().items()}
    if not counters:
        sd = {k: v for k, v in sd.items() if not k.endswith("num_batches_tracked")}
    if fc:
        sd["fc.weight"] = torch.randn(1000, 512)
        sd["fc.bias"] = torch.randn(1000)
    if rename:
        sd[rename[1]] = sd.pop(rename[0])
    path = tmp_path / "w.safetensors"
    save_file(sd, str(path))
    return path, sd


def test_full_torchvision_layout_has_218_tensors(tmp_path):
    _, sd = _fake_weights(tmp_path)
    assert len(sd) == 218        # matches resnet34.safetensors: 6 + 192 + 18 + 2


@pytest.mark.parametrize("counters", [True, False])
def test_strict_load(tmp_path, counters):
    path, sd = _fake_weights(tmp_path, counters=counters)
    enc = ResNet34Encoder()
    rep = load_resnet34_weights(enc, path)
    assert rep["dropped"] == ["fc.bias", "fc.weight"]
    assert torch.equal(enc.layer3[2].conv1.weight, sd["layer3.2.conv1.weight"])


def test_wrong_key_fails(tmp_path):
    path, _ = _fake_weights(tmp_path, rename=("layer1.0.conv1.weight", "embedder.conv.weight"))
    with pytest.raises(RuntimeError, match="do not match"):
        load_resnet34_weights(ResNet34Encoder(), path)


@pytest.mark.parametrize("size,n", [(64, 6), (96, 4)])
def test_shapes(size, n):
    net = SCDNet(n).eval()
    x = torch.randn(2, 3, size, size)
    out = net(x, x)
    assert out["sem1"].shape == (2, n, size, size) and out["change"].shape == (2, 2, size, size)


@pytest.mark.parametrize("os_,deep", [(32, 2), (16, 4), (8, 8)])
def test_output_stride_sets_the_deep_feature_size(os_, deep):
    enc = ResNet34Encoder(output_stride=os_).eval()
    feats = enc(torch.randn(1, 3, 64, 64))
    assert [f.shape[-1] for f in feats[:2]] == [16, 8]
    assert feats[3].shape[-1] == deep and feats[2].shape[-1] == (4 if os_ == 32 else deep)


def test_output_stride_8_loads_the_same_weights_and_keeps_output_shapes(tmp_path):
    path, sd = _fake_weights(tmp_path)
    enc = ResNet34Encoder(output_stride=8)
    load_resnet34_weights(enc, path)                     # same parameter names and shapes
    assert torch.equal(enc.layer4[0].downsample[0].weight, sd["layer4.0.downsample.0.weight"])
    assert enc.layer3[0].conv1.stride == (1, 1) and enc.layer4[0].downsample[0].stride == (1, 1)
    net = SCDNet(4, output_stride=8).eval()
    x = torch.randn(2, 3, 52, 52)                        # not a multiple of 32
    out = net(x, x)
    assert out["sem1"].shape == (2, 4, 52, 52) and out["change"].shape == (2, 2, 52, 52)
    with pytest.raises(ValueError, match="output_stride"):
        ResNet34Encoder(output_stride=4)


def test_input_size_resizes_inside_and_returns_native_size():
    torch.manual_seed(0)
    net = SCDNet(4, input_size=64).eval()
    x = torch.randn(2, 3, 52, 52)                        # smaller than input_size: resized up inside
    out = net(x, x, return_features=True)
    assert out["sem1"].shape == (2, 4, 52, 52) and out["change"].shape == (2, 2, 52, 52)
    assert out["feat1"].shape == (2, 128, 16, 16)        # the network ran on 64 x 64 inputs
    plain = SCDNet(4).eval()
    plain.load_state_dict(net.state_dict())
    x64 = torch.nn.functional.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
    ref = plain(x64, x64, return_features=True)          # the same weights on the enlarged images
    assert torch.allclose(ref["feat1"], out["feat1"], atol=1e-6)
    y = torch.randn(1, 3, 64, 64)                        # already at input_size: unchanged network
    assert torch.allclose(net(y, y)["sem1"], plain(y, y)["sem1"], atol=1e-6)
    with pytest.raises(ValueError, match="input_size"):
        SCDNet(4, input_size=16)


def test_return_features_adds_decoder_features_only():
    torch.manual_seed(0)
    net = SCDNet(6).eval()
    x1, x2 = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    a = net(x1, x2)
    b = net(x1, x2, return_features=True)
    assert set(b) == set(a) | {"feat1", "feat2"} and all(torch.equal(a[k], b[k]) for k in a)
    assert b["feat1"].shape == (2, 128, 16, 16) and b["feat2"].shape == (2, 128, 16, 16)
