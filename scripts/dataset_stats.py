"""Per-date RGB mean and standard deviation (0-255 scale) of a dataset's training pool.

    python scripts/dataset_stats.py --dataset jl1 --root ~/data/JL1

The pool is the official train split minus splits/<dataset>/val.txt when validation is carved from
train (SECOND, JL1; run scripts/make_splits.py first), or the whole train split otherwise.
Images only: no label file is opened. Statistics are over all pixels of each date (t1 = first image
folder, t2 = second), the convention of the per-date values in certscd/constants.py.

Prints the four lines for the dataset's DatasetSpec. With --write it puts them into
certscd/constants.py itself and sets stats_measured=True, but only for a spec whose statistics are
still stand-ins (stats_measured=False); measured values (e.g. SECOND's) are never changed, and a second
--write is a no-op. For a dataset whose values are already in the spec, it prints them for comparison.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
from _common import ROOT  # noqa: F401

from certscd.constants import get_dataset_spec

STAND_IN_NOTE = """    # Stand-ins (ImageNet statistics on the 0-255 scale) until scripts/dataset_stats.py has measured
    # the per-date statistics of the training pool; stats_measured=False blocks their use.
"""
from certscd.data.datasets import build_dataset, has_official_val
from certscd.data.splits import read_ids, val_path


def pool_ids(dataset: str, root: str, split_dir: str) -> tuple[list[str], str]:
    ids = list(build_dataset(dataset, root, split="train", images_only=True).ids)
    if has_official_val(dataset):
        return ids, "the whole train split (the validation set is the dataset's own val/ folder)"
    vp = val_path(split_dir, dataset)
    if not vp.is_file():
        sys.exit(f"{vp} not found: run scripts/make_splits.py --dataset {dataset} first")
    val = set(read_ids(vp))
    pool = [i for i in ids if i not in val]
    return pool, f"train minus {len(val)} validation pairs ({vp})"


def date_stats(ds, ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.zeros((2, 3))
    sq = np.zeros((2, 3))
    n = 0
    for k, sid in enumerate(ids):
        for d, img in enumerate(ds._load_images(sid)):
            x = img.reshape(-1, 3).astype(np.float64)
            s[d] += x.sum(0)
            sq[d] += (x * x).sum(0)
        n += img.shape[0] * img.shape[1]
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(ids)} pairs", flush=True)
    mean = s / n
    std = np.sqrt(np.maximum(sq / n - mean ** 2, 0.0))
    return mean[0], std[0], mean[1], std[1]


def fmt(v) -> str:
    return "(" + ", ".join(f"{x:.2f}" for x in v) + ")"


def write_stats(path: Path, name: str, values: dict, note: str) -> bool:
    """Replace the stand-in statistics of the spec ``<NAME> = DatasetSpec(...)`` in constants.py.
    Returns False (file untouched) when that spec already says stats_measured=True."""
    text = path.read_text()
    head = f"{name.upper()} = DatasetSpec("
    if head not in text:
        raise SystemExit(f"{path}: no '{head}' block")
    start = text.index(head)
    end = text.index("\n)\n", start) + 3
    block = text[start:end]
    if "stats_measured=False," not in block:
        if "stats_measured" not in block or "stats_measured=True," in block:
            return False                               # measured values: never overwritten
        raise SystemExit(f"{path}: cannot read the stats_measured line of the {name} spec")
    for key, v in values.items():
        block, n = re.subn(rf"{key}=\([^)]*\),", f"{key}={fmt(v)},", block)
        if n != 1:
            raise SystemExit(f"{path}: {key} found {n} times in the {name} spec")
    block = block.replace("stats_measured=False,", "stats_measured=True,")
    block = block.replace(STAND_IN_NOTE, f"    # {note}\n")
    new = text[:start] + block + text[end:]
    compile(new, str(path), "exec")
    path.write_text(new)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--write", action="store_true", help="put the values into constants.py (stand-in specs only)")
    ap.add_argument("--constants", default=None, help="the constants file to write (default: certscd/constants.py)")
    args = ap.parse_args()

    spec = get_dataset_spec(args.dataset)
    ids, what = pool_ids(spec.name, args.root, args.split_dir)
    print(f"{spec.name}: {len(ids)} pairs = {what}")
    ds = build_dataset(spec.name, args.root, split="train", ids=ids, images_only=True)
    m1, s1, m2, s2 = date_stats(ds, ids)

    print("\nper-date statistics of the training pool:")
    print(f"    mean_t1={fmt(m1)},\n    std_t1={fmt(s1)},\n    mean_t2={fmt(m2)},\n    std_t2={fmt(s2)},")
    if spec.stats_measured:
        print(f"\nvalues in the spec now: mean_t1={fmt(spec.mean_t1)} std_t1={fmt(spec.std_t1)} "
              f"mean_t2={fmt(spec.mean_t2)} std_t2={fmt(spec.std_t2)}")
    if args.write:
        path = Path(args.constants) if args.constants else ROOT / "certscd" / "constants.py"
        done = write_stats(path, spec.name, {"mean_t1": m1, "std_t1": s1, "mean_t2": m2, "std_t2": s2},
                           f"Per-date statistics of the {len(ids)}-pair training pool "
                           f"(scripts/dataset_stats.py, {time.strftime('%Y-%m-%d')}).")
        print(f"--write: written into {path} (stats_measured=True)" if done else
              f"--write: {path} already holds measured statistics for {spec.name}; not changed")
    elif not spec.stats_measured:
        print("\nthese are stand-ins in the spec: run again with --write to put the values in")


if __name__ == "__main__":
    main()
