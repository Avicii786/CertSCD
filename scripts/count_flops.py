"""Parameters and FLOPs of the network for one image pair.

    python scripts/count_flops.py --dataset second --size 512
    python scripts/count_flops.py --dataset jl1 --size 256

Pseudo-label rules run only during training (teacher side), so inference cost is
identical for every method that uses this network.
"""

import argparse

import torch
from _common import ROOT  # noqa: F401
from torch.utils.flop_counter import FlopCounterMode

from certscd.constants import get_dataset_spec
from certscd.models import SCDNet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="second", choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--decoder-channels", type=int, default=128)
    args = ap.parse_args()
    spec = get_dataset_spec(args.dataset)
    net = SCDNet(spec.num_lulc, args.decoder_channels).eval()
    x = torch.randn(1, 3, args.size, args.size)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(x, x)
    params = sum(p.numel() for p in net.parameters())
    flops = fc.get_total_flops()
    print(f"{spec.name} @ {args.size}x{args.size}, one pair")
    print(f"  parameters : {params / 1e6:.2f} M")
    print(f"  FLOPs      : {flops / 1e9:.2f} GFLOPs  (= {flops / 2e9:.2f} G multiply-adds)")


if __name__ == "__main__":
    main()
