"""Measure peak GPU memory and seconds per iteration BEFORE launching real runs.

    python scripts/benchmark_step.py --mode semi --size 512 --labeled-bs 8 --unlabeled-bs 8
    python scripts/benchmark_step.py --mode semi --size 384 --labeled-bs 8 --unlabeled-bs 8
    python scripts/benchmark_step.py --mode supervised --size 512 --labeled-bs 8

Runs the real SCDModule training step (semi mode: teacher pass, B1 pseudo-labels, UniMatch
streams unless --no-unimatch, EMA) through a Lightning Trainer on random tensors, so no
dataset is needed. Use it to pick batch sizes / train_crop that fit in 16 GB and to
estimate hours per run.
"""

import argparse
import statistics
import time

import pytorch_lightning as pl
import torch
from _common import ROOT  # noqa: F401
from torch.utils.data import DataLoader, Dataset

from certscd.constants import get_dataset_spec
from certscd.engine import SCDModule


class RandomPairs(Dataset):
    def __init__(self, size: int, num_lulc: int, labeled: bool, n: int = 10_000) -> None:
        self.size, self.n_cls, self.labeled, self.n = size, num_lulc, labeled, n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i):
        s = self.size
        out = {"img_t1": torch.randn(3, s, s), "img_t2": torch.randn(3, s, s), "name": str(i)}
        if self.labeled:
            change = torch.zeros(s, s, dtype=torch.long)
            change[s // 4: s // 2, s // 4: s // 2] = 1
            l1 = torch.randint(1, self.n_cls + 1, (s, s)) * change
            l2 = (l1 % self.n_cls + 1) * change
            out.update(label_t1=l1, label_t2=l2, change=change)
        return out


class Timer(pl.Callback):
    def __init__(self) -> None:
        self.times, self._t = [], None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.times.append(time.perf_counter() - self._t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="second", choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--mode", default="semi", choices=["semi", "supervised"])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--labeled-bs", type=int, default=8)
    ap.add_argument("--unlabeled-bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--plan-steps", type=int, default=16650, help="to extrapolate hours per run")
    ap.add_argument("--unimatch", action=argparse.BooleanOptionalAction, default=True,
                    help="semi mode: UniMatch-style streams (2 strong views + feature perturbation), "
                         "as in configs/framework_configs/unimatch.yaml")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")   # same as scripts/train.py

    spec = get_dataset_spec(args.dataset)
    semi = args.mode == "semi"
    model = SCDModule(dataset=spec.name, semi=semi, rule="softmax_perhead", tau=0.95,
                      n_strong=2 if args.unimatch else 1, fp_weight=0.5 if args.unimatch else 0.0,
                      ssl_warmup_steps=0, backbone_weights=None, warmup_steps=1)
    lab = DataLoader(RandomPairs(args.size, spec.num_lulc, True), batch_size=args.labeled_bs, num_workers=2)
    if semi:
        from pytorch_lightning.utilities import CombinedLoader
        unl = DataLoader(RandomPairs(args.size, spec.num_lulc, False), batch_size=args.unlabeled_bs, num_workers=2)
        loader = CombinedLoader({"labeled": lab, "unlabeled": unl}, mode="min_size")
    else:
        loader = lab
    gpu = torch.cuda.is_available()
    timer = Timer()
    trainer = pl.Trainer(accelerator="gpu" if gpu else "cpu", devices=1,
                         precision="bf16-mixed" if gpu else "32", max_steps=args.steps, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False, limit_val_batches=0,
                         callbacks=[timer], benchmark=gpu, num_sanity_val_steps=0)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    trainer.fit(model, train_dataloaders=loader)
    times = timer.times[5:] or timer.times
    sec = statistics.median(times)
    print(f"\n{spec.name} {args.mode}" + (" (UniMatch streams)" if semi and args.unimatch else "") + f", {args.size}x{args.size}, "
          f"labeled bs {args.labeled_bs}" + (f" + unlabeled bs {args.unlabeled_bs}" if semi else ""))
    print(f"  median time / iteration : {sec:.3f} s")
    print(f"  {args.plan_steps} iterations     : {sec * args.plan_steps / 3600:.1f} h (training only, no validation)")
    if gpu:
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        print(f"  peak GPU memory         : {peak:.1f} GiB of {total:.1f} GiB")


if __name__ == "__main__":
    main()
