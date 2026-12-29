"""Pure-PyTorch adaptive (per-pixel kernel) convolution, the operation of FeatUp / SimFeatUp's
compiled ``AdaptiveConv`` extension, used by SegEarth-OV's joint bilateral upsampler:

    input   x       (B, C, H + K - 1, W + K - 1)   (already padded by the caller)
    filters f       (B, H, W, K, K)                 (one K x K kernel per output pixel)
    output  out     (B, C, H, W)
    out[b, c, h, w] = sum_{i, j} x[b, c, h + i, w + j] * f[b, h, w, i, j]

Same computation as the CUDA kernel (cross-correlation, no kernel flip), so it can replace it
when the extension is not built. Inference only (no custom backward). Memory: one (B, C, H, W)
float32 accumulator; the K * K shifted products are added one at a time.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def adaptive_conv(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    b, h, w, k, k2 = filters.shape
    if k != k2:
        raise ValueError(f"filters must be (B, H, W, K, K), got {tuple(filters.shape)}")
    if x.shape[0] != b or x.shape[-2:] != (h + k - 1, w + k - 1):
        raise ValueError(f"input {tuple(x.shape)} does not match filters {tuple(filters.shape)} "
                         f"(expected spatial size {(h + k - 1, w + k - 1)})")
    f = filters.float()
    out = torch.zeros((b, x.shape[1], h, w), device=x.device, dtype=torch.float32)
    for i in range(k):
        for j in range(k):
            out += x[:, :, i:i + h, j:j + w].float() * f[:, None, :, :, i, j]
    return out.to(x.dtype)


class TorchAdaptiveConv:
    """Drop-in for the extension's autograd Function: ``TorchAdaptiveConv.apply(x, filters)``."""

    @staticmethod
    def apply(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
        return adaptive_conv(x, filters)


__all__ = ["adaptive_conv", "TorchAdaptiveConv"]
