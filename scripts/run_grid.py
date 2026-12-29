"""Train one method over label fractions x draws, then evaluate each run on test.

    python scripts/run_grid.py --dataset second --root ~/data/SECOND \
        --config configs/main_configs/semi_softmax.yaml \
        --config configs/framework_configs/unimatch.yaml --fractions 0.0625 0.125 0.25 0.5 --draws 0 1 2

    # ablation overlay(s) after the main config; extra train.py overrides after "--"
    python scripts/run_grid.py --dataset second --root ~/data/SECOND \
        --config configs/main_configs/semi_softmax.yaml --config configs/framework_configs/unimatch.yaml \
        --config configs/ablation_configs/no_sc.yaml \
        --fractions 0.0625 0.125 --draws 0 1 -- --data.train_crop 384

Each run uses seed_everything = draw. After training, the best checkpoint (by
val_select_sek: the EMA teacher for semi runs) is evaluated on test with
scripts/evaluate.py: the selected model (teacher for semi runs) and, for semi runs,
the student too for reference. Summarise everything afterwards with
scripts/collect_results.py. A failed run is reported and the grid continues.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[1]   # the repo it is run from (symlinks kept)


def newest_best_ckpt(since: float) -> Path | None:
    cands = [p for p in (ROOT / "experiments").rglob("best-*.ckpt") if p.stat().st_mtime >= since]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def keeps_ema(ck) -> bool:
    """True when the run kept an EMA teacher (semi runs, labeled-only runs with ema_teacher)."""
    import torch
    hp = torch.load(ck, map_location="cpu", weights_only=False).get("hyper_parameters", {})
    return bool(hp.get("semi") or hp.get("ema_teacher"))


def main() -> None:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--config", action="append", required=True, help="main config, then overlays")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.0625, 0.125, 0.25, 0.5])
    ap.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)
    semi = any("semi_" in Path(c).name for c in args.config)

    failures = []
    for frac in args.fractions:
        for d in args.draws:
            start = time.time() - 1
            cmd = [sys.executable, "scripts/train.py", "fit", "--config", "configs/base/trainer.yaml",
                   "--config", f"configs/base/{args.dataset}.yaml"]
            for c in args.config:
                cmd += ["--config", c]
            cmd += ["--data.root", args.root, "--data.label_fraction", str(frac), "--data.draw", str(d),
                    "--seed_everything", str(d), *extra]
            print(f"\n=== fraction {frac}  draw {d} ===\n" + " ".join(cmd), flush=True)
            if subprocess.run(cmd, cwd=ROOT).returncode != 0:
                failures.append((frac, d, "train"))
                continue
            if args.no_eval:
                continue
            ck = newest_best_ckpt(start)
            if ck is None:
                failures.append((frac, d, "no checkpoint"))
                continue
            for who in (["teacher", "student"] if (semi or keeps_ema(ck)) else ["student"]):
                ev = [sys.executable, "scripts/evaluate.py", "--ckpt", str(ck), "--root", args.root,
                      "--model", who]
                if subprocess.run(ev, cwd=ROOT).returncode != 0:
                    failures.append((frac, d, f"eval {who}"))
    print("\nall runs finished" + (f"; FAILURES: {failures}" if failures else " without failures"))
    print("summarise with: python scripts/collect_results.py")


if __name__ == "__main__":
    main()
