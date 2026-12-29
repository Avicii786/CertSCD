"""The SCD network: shared ResNet-34 encoder, shared FPN
decoder, change branch, a semantic head shared by both dates and a change head.

forward(x1, x2) returns raw logits at input resolution:
    {"sem1": (B, N, H, W), "sem2": (B, N, H, W), "change": (B, 2, H, W)}
with change channel 0 = unchanged, 1 = changed, read as softmax scores by the
training module.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from certscd.models.resnet import ResNet34Encoder, load_resnet34_weights


def conv_bn_relu(cin: int, cout: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def shared_channel_dropout(t: torch.Tensor, b: int, p: float) -> torch.Tensor:
    """Channel dropout on stacked bi-temporal features t = [date 1 (b); date 2 (b)].

    One Bernoulli channel mask per PAIR, applied to both dates (kept channels scaled by
    1 / (1 - p), as nn.Dropout2d does). A dropped channel is zero at both dates, so it adds
    no difference between them: the perturbation never creates a fake change. Independent
    masks per date would turn half of every channel into a t1-t2 difference, and training
    the change head to call such pixels "unchanged" teaches it to ignore real differences.
    UniMatch's change-detection code keeps the same property by dropping channels of the
    difference features |f1 - f2| (more-scenarios/remote-sensing/model/semseg/deeplabv3plus.py).
    """
    keep = torch.empty(b, t.shape[1], 1, 1, device=t.device, dtype=t.dtype).bernoulli_(1.0 - p)
    keep = keep / (1.0 - p)
    return t * torch.cat([keep, keep], dim=0)


class FPNDecoder(nn.Module):
    """Top-down FPN: P4 = lat4(E4); P_k = smooth_k(lat_k(E_k) + up(P_{k+1})), k = 3, 2, 1.

    The three merge steps are "Up 1/2/3" in Fig. a (strides 16, 8, 4). Output is
    P1 at stride 4 with ``channels`` channels.
    """

    def __init__(self, in_channels=(64, 128, 256, 512), channels: int = 128) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, channels, 1, bias=False), nn.BatchNorm2d(channels))
            for c in in_channels
        )
        self.smooth = nn.ModuleList(conv_bn_relu(channels, channels) for _ in in_channels[:-1])

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        p = self.lateral[3](feats[3])
        for k in (2, 1, 0):
            lat = self.lateral[k](feats[k])
            p = F.interpolate(p, size=lat.shape[-2:], mode="bilinear", align_corners=False)
            p = self.smooth[k](lat + p)
        return p


class ChangeBranch(nn.Module):
    """Concat(F1, F2, |F1 - F2|) -> ConvBNReLU(3C -> C) -> ConvBNReLU(C -> C)."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.body = nn.Sequential(conv_bn_relu(3 * channels, channels), conv_bn_relu(channels, channels))

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        return self.body(torch.cat([f1, f2, (f1 - f2).abs()], dim=1))


class SCDNet(nn.Module):
    def __init__(self, num_lulc: int, decoder_channels: int = 128,
                 backbone_weights: str | None = None, output_stride: int = 32,
                 input_size: int | None = None) -> None:
        super().__init__()
        if input_size is not None and input_size < 32:
            raise ValueError(f"input_size must be at least 32, got {input_size}")
        self.num_lulc = num_lulc
        self.input_size = input_size
        self.encoder = ResNet34Encoder(output_stride)
        self.weights_report = None
        if backbone_weights:
            self.weights_report = load_resnet34_weights(self.encoder, backbone_weights)
        self.decoder = FPNDecoder(ResNet34Encoder.out_channels, decoder_channels)
        self.change_branch = ChangeBranch(decoder_channels)
        self.sem_head = nn.Conv2d(decoder_channels, num_lulc, 1)   # shared by both dates
        self.change_head = nn.Conv2d(decoder_channels, 2, 1)

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        enc = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, feature_dropout: float = 0.0,
                return_features: bool = False) -> dict[str, torch.Tensor]:
        """``feature_dropout`` > 0: channel dropout on every encoder level before decoding,
        applied whatever the module mode, with ONE channel mask per pair shared by both dates
        (``shared_channel_dropout``). This is the feature-perturbation stream of UniMatch
        (Yang et al., CVPR 2023), used only on the weak view of unlabeled pairs during
        semi-supervised training; inference never sets it.
        ``return_features``: also return the decoder features of each date at stride 4,
        "feat1" / "feat2" (B, C, H/4, W/4), e.g. for transition-similarity analysis.
        ``input_size`` (set at construction): both images are first resized (bilinear) to
        input_size x input_size (as the Bi-SRNet / SCanNet code enlarges its inputs to 512);
        the logits are still returned at the size of the given images, so labels, losses and
        metrics stay at native resolution.
        """
        b = x1.shape[0]
        size = x1.shape[-2:]
        if self.input_size is not None and tuple(size) != (self.input_size, self.input_size):
            big = (self.input_size, self.input_size)
            x1 = F.interpolate(x1, size=big, mode="bilinear", align_corners=False)
            x2 = F.interpolate(x2, size=big, mode="bilinear", align_corners=False)
        feats = self.encoder(torch.cat([x1, x2], dim=0))           # both dates, shared weights
        if feature_dropout > 0:
            feats = [shared_channel_dropout(t, b, feature_dropout) for t in feats]
        f = self.decoder(feats)
        f1, f2 = f[:b], f[b:]
        fc = self.change_branch(f1, f2)
        up = lambda t: F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        out = {
            "sem1": up(self.sem_head(f1)),
            "sem2": up(self.sem_head(f2)),
            "change": up(self.change_head(fc)),
        }
        if return_features:
            out.update(feat1=f1, feat2=f2)
        return out


__all__ = ["SCDNet", "FPNDecoder", "ChangeBranch", "conv_bn_relu", "shared_channel_dropout"]
