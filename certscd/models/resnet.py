"""ResNet-34 encoder with torchvision/timm parameter names, plus a strict loader.

Written here (instead of importing torchvision) so the parameter names are
guaranteed to match ``pretrained/resnet34.safetensors`` (timm/resnet34.tv_in1k:
``conv1.weight``, ``bn1.*``, ``layer1.0.conv1.weight``, ..., ``fc.*``).

The loader fails loudly if any encoder parameter is missing, unexpected or has
the wrong shape. Only ``fc.*`` (the ImageNet classifier) is dropped, and
``*.num_batches_tracked`` counters may be absent from the file.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: nn.Module | None = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet34Encoder(nn.Module):
    """Returns the four stage outputs, channels 64/128/256/512.

    ``output_stride`` 32 (default): strides 4/8/16/32, the standard ResNet-34.
    ``output_stride`` 8: layer3 and layer4 keep stride 1, so the outputs are at strides 4/8/8/8,
    as in the encoders of Bi-SRNet, SSCD-l, SCanNet, TED and TBFFNet (their first convolution of
    layer3 / layer4 and its downsample get stride 1; no dilation). Same parameters, same weights.
    """

    out_channels = (64, 128, 256, 512)

    def __init__(self, output_stride: int = 32) -> None:
        super().__init__()
        if output_stride not in (8, 16, 32):
            raise ValueError(f"output_stride must be 8, 16 or 32, got {output_stride}")
        self.output_stride = output_stride
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self._inplanes = 64
        self.layer1 = self._make_layer(64, 3, 1)
        self.layer2 = self._make_layer(128, 4, 2)
        self.layer3 = self._make_layer(256, 6, 2 if output_stride >= 16 else 1)
        self.layer4 = self._make_layer(512, 3, 2 if output_stride == 32 else 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self._inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self._inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self._inplanes, planes, stride, downsample)]
        self._inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return [c1, c2, c3, c4]


def load_resnet34_weights(encoder: ResNet34Encoder, path: str | Path) -> dict:
    """Strictly load ImageNet weights from a .safetensors (or torch .pth) file.

    Returns a small report dict. Raises RuntimeError on any mismatch.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"backbone weights not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    dropped = sorted(k for k in state if k.startswith("fc."))
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}

    own = encoder.state_dict()
    unexpected = sorted(set(state) - set(own))
    missing = sorted(set(own) - set(state))
    missing_real = [k for k in missing if not k.endswith("num_batches_tracked")]
    bad_shape = sorted(k for k in set(state) & set(own) if state[k].shape != own[k].shape)
    if unexpected or missing_real or bad_shape:
        raise RuntimeError(
            f"ResNet-34 weights in {path} do not match the encoder.\n"
            f"  unexpected ({len(unexpected)}): {unexpected[:8]}\n"
            f"  missing ({len(missing_real)}): {missing_real[:8]}\n"
            f"  wrong shape ({len(bad_shape)}): {bad_shape[:8]}"
        )
    encoder.load_state_dict(state, strict=False)
    return {"path": str(path), "loaded": len(state), "dropped": dropped,
            "missing_counters": len(missing) - len(missing_real)}


__all__ = ["BasicBlock", "ResNet34Encoder", "load_resnet34_weights"]
