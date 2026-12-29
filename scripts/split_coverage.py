"""Transition coverage of every labeled subset.

    python scripts/split_coverage.py --dataset second --root ~/data/SECOND

For each draw and fraction, counts changed pixels and images per from-to
transition in the LABELED ids (same-class changes such as building -> building
included), and flags:
  * CLASSES missing at t1 or t2 among the labeled changed pixels. The semantic
    heads are trained per date, so this is what decides a re-draw. A draw made with
    make_splits.py --cover-min-pairs K (recorded in draw<d>/draw_seed.json) requires
    only the classes in at least K pool pairs at that date; rarer missing classes are
    listed apart, without a re-draw (Hi-UCD mini: K = 20);
  * transitions present in the pool but absent from a labeled subset (reported
    only: rare transitions are expected to be missing at 1/16).
Per-image histograms of the train split are cached in
splits/<dataset>/pair_histograms.npz, so later runs are instant.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from _common import ROOT  # noqa: F401

from certscd.constants import get_dataset_spec
from certscd.data.datasets import build_dataset
from certscd.data.label_stats import compute_pair_histograms
from certscd.data.splits import FRACTIONS, labeled_unlabeled_paths, read_ids


def load_or_compute(ds, cache: Path, workers: int) -> dict[str, np.ndarray]:
    if cache.is_file():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    print(f"computing per-image label histograms for {len(ds.ids)} pairs (cached to {cache})")
    res = compute_pair_histograms(ds, ds.ids, workers=workers)
    bad = [r for r in res if r["error"]]
    if bad:
        raise SystemExit(f"{len(bad)} label files failed, e.g. {bad[0]['id']}: {bad[0]['error']}. "
                         f"Run scripts/audit_labels.py first.")
    hists = {r["id"]: r["hist"] for r in res}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **hists)
    return hists


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    spec = get_dataset_spec(args.dataset)
    ds = build_dataset(spec.name, args.root, split="train")
    cache = Path(args.split_dir) / spec.name / "pair_histograms.npz"
    hists = load_or_compute(ds, cache, args.workers)
    names = spec.classes
    pairs = [(i, j) for i in range(1, spec.num_classes) for j in range(1, spec.num_classes)]
    pool_total = np.sum(list(hists.values()), axis=0)
    present = [(i, j) for (i, j) in pairs if pool_total[i, j] > 0]
    lulc = range(1, spec.num_classes)
    pool_t1 = {c: int(pool_total[c, 1:].sum()) for c in lulc}
    pool_t2 = {c: int(pool_total[1:, c].sum()) for c in lulc}
    pairs_t1 = {c: sum(int(h[c, 1:].sum() > 0) for h in hists.values()) for c in lulc}
    pairs_t2 = {c: sum(int(h[1:, c].sum() > 0) for h in hists.values()) for c in lulc}

    report = {}
    for d in args.draws:
        seed_file = Path(args.split_dir) / spec.name / f"draw{d}" / "draw_seed.json"
        k = json.loads(seed_file.read_text()).get("cover_min_pairs", 0) if seed_file.is_file() else 0
        k = max(1, int(k))
        for tag, frac in FRACTIONS:
            lab_path, _ = labeled_unlabeled_paths(args.split_dir, spec.name, d, frac)
            ids = read_ids(lab_path)
            sub = [hists[i] for i in ids]
            tot = np.sum(sub, axis=0)
            imgs = {f"{names[i]}->{names[j]}": int(sum(h[i, j] > 0 for h in sub)) for (i, j) in present}
            missing = [f"{names[i]}->{names[j]}" for (i, j) in present if tot[i, j] == 0]
            rare = [k for k, v in imgs.items() if 0 < v < 3]
            cls_t1 = {names[c]: int(tot[c, 1:].sum()) for c in lulc}
            cls_t2 = {names[c]: int(tot[1:, c].sum()) for c in lulc}
            miss_all = ([(f"t1:{names[c]}", pairs_t1[c]) for c in lulc if pool_t1[c] > 0 and tot[c, 1:].sum() == 0]
                        + [(f"t2:{names[c]}", pairs_t2[c]) for c in lulc if pool_t2[c] > 0 and tot[1:, c].sum() == 0])
            miss_cls = [s for s, n in miss_all if n >= k]                 # required: decides a re-draw
            miss_rare = [s for s, n in miss_all if n < k]                 # in fewer than k pool pairs: not required
            report[f"draw{d}/{tag}"] = {
                "labeled_pairs": len(ids), "changed_pixels": int(tot[1:, 1:].sum()),
                "transition_pixels": {f"{names[i]}->{names[j]}": int(tot[i, j]) for (i, j) in present},
                "transition_images": imgs, "missing_transitions": missing,
                "transitions_in_fewer_than_3_images": rare,
                "class_pixels_t1": cls_t1, "class_pixels_t2": cls_t2, "missing_classes": miss_cls,
                "missing_rare_classes": miss_rare, "cover_min_pairs": k if k > 1 else 0,
            }
            cflag = (f"CLASS MISSING {miss_cls} -> re-draw" if miss_cls else
                     "all required classes present" if miss_rare else "all classes present")
            if miss_rare:
                cflag += f" (rare, not required: {miss_rare})"
            tflag = f"{len(missing)} transitions absent" if missing else "all transitions present"
            print(f"draw {d} {tag:>4}: {len(ids):5d} pairs | {cflag} | {tflag}"
                  + (f" | <3 images: {len(rare)}" if rare else ""))
            if missing:
                print(f"            absent: {missing}")
    out = Path(args.split_dir) / spec.name / "coverage.json"
    out.write_text(json.dumps({"pool_transitions_present": len(present), "splits": report}, indent=2))
    print(f"\nreport saved to {out}")


if __name__ == "__main__":
    main()
