"""Pure-PyTorch adaptive convolution: equals an independent unfold formulation and a hand case."""

import pytest
import torch
import torch.nn.functional as F

from certscd.teachers.adaptive_conv import TorchAdaptiveConv, adaptive_conv


def _reference(x, f):
    """out = sum over the K*K window of unfold(x) weighted by the per-pixel kernel."""
    b, h, w, k, _ = f.shape
    cols = F.unfold(x.double(), k).view(b, x.shape[1], k * k, h, w)     # window order i * K + j
    wts = f.double().reshape(b, h, w, k * k).permute(0, 3, 1, 2)       # (B, K*K, H, W)
    return (cols * wts[:, None]).sum(2)


@pytest.mark.parametrize("k", [3, 7])
def test_matches_unfold_reference(k):
    torch.manual_seed(k)
    b, c, h, w = 2, 5, 9, 11
    x = torch.randn(b, c, h + k - 1, w + k - 1)
    f = torch.randn(b, h, w, k, k)
    out = adaptive_conv(x, f)
    assert out.shape == (b, c, h, w) and out.dtype == x.dtype
    assert torch.allclose(out.double(), _reference(x, f), atol=1e-4)


def test_hand_case_is_cross_correlation():
    x = torch.arange(16.0).view(1, 1, 4, 4)      # output 2 x 2 with K = 3
    f = torch.zeros(1, 2, 2, 3, 3)
    f[0, :, :, 0, 2] = 1.0                       # pick the top-right neighbour, no flip
    out = TorchAdaptiveConv.apply(x, f)
    assert out[0, 0].tolist() == [[2.0, 3.0], [6.0, 7.0]]


def test_half_precision_and_shape_checks():
    x = torch.randn(1, 4, 8, 8).half()
    f = torch.rand(1, 6, 6, 3, 3).half()
    assert adaptive_conv(x, f).dtype == torch.half
    with pytest.raises(ValueError):
        adaptive_conv(torch.randn(1, 4, 7, 8), torch.rand(1, 6, 6, 3, 3))
