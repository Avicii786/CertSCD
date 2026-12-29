"""Evaluate a checkpoint on the test (or validation) split and save the metrics as JSON.

    python scripts/evaluate.py --ckpt <run>/checkpoints/best-....ckpt --root ~/data/SECOND
    python scripts/evaluate.py --ckpt <ckpt> --root ~/data/SECOND --model student     # force one model
    python scripts/evaluate.py --ckpt <ckpt> --root ~/data/SECOND --split val

--model auto (default) evaluates the model the run selects checkpoints with: the EMA
teacher for runs that keep one (semi-supervised runs, and labeled-only runs with
``ema_teacher: true``; select_model: teacher), the network otherwise.

Why not ``train.py test``: with ``--ckpt_path`` Lightning's CLI reloads the
model settings stored in the checkpoint and overrides command-line changes, so
the student/teacher choice could not be switched there. This script loads the
checkpoint directly. Metrics follow the Eval_SCD.py protocol (certscd/metrics).
Output: <run_dir>/eval_<split>_<student|teacher>.json unless --out is given.
"""

import argparse
import json
from pathlib import Path

import torch
from _common import ROOT  # noqa: F401

from certscd.data.datasets import build_dataset, has_official_val
from certscd.data.splits import read_ids, val_path
from certscd.engine import SCDModule, scd_maps
from certscd.metrics import SCDMetrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--model", default="auto", choices=["auto", "student", "teacher"])
    ap.add_argument("--use-teacher", action="store_true", help="same as --model teacher")
    ap.add_argument("--split-dir", default=None, help="defaults to the one used in training")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")   # same as scripts/train.py

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    dm = ckpt.get("datamodule_hyper_parameters", {}) or {}
    module = SCDModule.load_from_checkpoint(str(ckpt_path), map_location="cpu", backbone_weights=None)
    ds_name = module.spec.name
    choice = "teacher" if args.use_teacher else args.model
    if choice == "auto":
        choice = ("teacher" if module.teacher is not None and module.hparams.get("select_model", "student") == "teacher"
                  and module._teacher_is_ready() else "student")
    if choice == "teacher" and not module._teacher_is_ready():
        raise SystemExit("--model teacher: this checkpoint has no initialised EMA teacher")
    net = (module.teacher if choice == "teacher" else module.net).eval()
    norm = dm.get("normalization", "dataset")
    if args.split == "test":
        ds = build_dataset(ds_name, args.root, split="test", normalization=norm)
    elif not has_official_val(ds_name):
        split_dir = args.split_dir or dm.get("split_dir", "splits")
        ds = build_dataset(ds_name, args.root, split="train", ids=read_ids(val_path(split_dir, ds_name)),
                           normalization=norm)
    else:
        ds = build_dataset(ds_name, args.root, split="val", normalization=norm)

    dev = torch.device(args.device)
    net.to(dev)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.num_workers)
    metrics = SCDMetrics(module.spec.num_classes)
    with torch.no_grad():
        for batch in loader:
            x1, x2 = batch["img_t1"].to(dev), batch["img_t2"].to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = net(x1, x2)
            logits = {k: v.float() for k, v in logits.items()}
            p1, p2 = scd_maps(logits)
            metrics.update(p1, p2, batch["label_t1"].to(dev), batch["label_t2"].to(dev))
    m = metrics.compute()
    result = {**m, "model": choice, "split": args.split, "pairs": len(ds), "dataset": ds_name,
              "checkpoint": str(ckpt_path), "global_step": ckpt.get("global_step"),
              "label_fraction": dm.get("label_fraction"), "draw": dm.get("draw"),
              "rule": module.hparams.rule if module.hparams.semi else None}
    out = Path(args.out) if args.out else ckpt_path.parent.parent / f"eval_{args.split}_{choice}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"{ds_name} {args.split} ({len(ds)} pairs), {choice}: "
          f"SeK {m['sek']:.4f}  mIoU {m['miou']:.4f}  Fscd {m['fscd']:.4f}  OA {m['oa']:.4f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
