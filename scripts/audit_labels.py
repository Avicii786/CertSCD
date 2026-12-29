"""Audit the label files of one split.

    python scripts/audit_labels.py --dataset second --root ~/data/SECOND --split train
    python scripts/audit_labels.py --dataset second --root ~/data/SECOND --split test
    python scripts/audit_labels.py --dataset jl1 --root ~/data/JL1 --split train
    python scripts/audit_labels.py --dataset hiucd_mini --root ~/data/HiUCD_mini_512 --split val

Reports (and saves as JSON):
  * unknown label colours (files that fail the colormap lookup)
  * pixels where the two semantic maps disagree on change (one date 0, the other not)
  * pixels where the provided label_bcd disagrees with the change derived from the maps
  * SAME-CLASS CHANGES: changed pixels with the same class at both dates (e.g. a building
    demolished and rebuilt). The strict transition frame assumes "unchanged <=> same class";
    if these are >= 1% of changed pixels, use the general frame (same class does NOT imply
    unchanged).
  * changed-pixel ratio, class frequencies, and the from-to transition matrix
  * unlabeled pixels (255, Hi-UCD mini): counted apart; every other number is over labelled pixels
"""

import argparse
import json
from pathlib import Path

import numpy as np
from _common import ROOT  # noqa: F401  (sets sys.path)

from certscd.constants import get_dataset_spec
from certscd.data.datasets import build_dataset
from certscd.data.label_stats import compute_pair_histograms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="JSON path (default experiments/analysis/audit_<ds>_<split>.json)")
    args = ap.parse_args()

    spec = get_dataset_spec(args.dataset)
    ds = build_dataset(spec.name, args.root, split=args.split)
    ids = ds.ids[: args.max_samples] if args.max_samples > 0 else ds.ids
    print(f"auditing {spec.name}/{args.split}: {len(ids)} pairs, bcd folder present: {ds.has_bcd()}")
    results = compute_pair_histograms(ds, ids, workers=args.workers, check_bcd=True)

    errors = [(r["id"], r["error"]) for r in results if r["error"]]
    hists = [r["hist"] for r in results if r["hist"] is not None]
    total = np.sum(hists, axis=0) if hists else np.zeros((spec.num_classes,) * 2, dtype=np.int64)
    n_pix = int(total.sum())
    ignored = int(sum(r["ignored"] or 0 for r in results))
    unchanged = int(total[0, 0])
    footprint = int(total[0, 1:].sum() + total[1:, 0].sum())
    changed = int(total[1:, 1:].sum())
    same_class = int(np.trace(total[1:, 1:]))
    imgs_same = [r["id"] for r in results if r["hist"] is not None and np.trace(r["hist"][1:, 1:]) > 0]
    imgs_foot = [r["id"] for r in results if r["hist"] is not None
                 and (r["hist"][0, 1:].sum() + r["hist"][1:, 0].sum()) > 0]
    bcd = [r["bcd_disagree"] for r in results if r["bcd_disagree"] is not None]
    imgs_bcd = [r["id"] for r in results if r["bcd_disagree"]]

    names = spec.classes
    transitions = []
    for i in range(1, spec.num_classes):
        for j in range(1, spec.num_classes):
            if i != j and total[i, j] > 0:
                transitions.append({"from": names[i], "to": names[j], "pixels": int(total[i, j]),
                                    "share_of_changed": total[i, j] / max(changed, 1)})
    transitions.sort(key=lambda t: -t["pixels"])
    class_t1 = {names[k]: int(total[k, :].sum()) for k in range(spec.num_classes)}
    class_t2 = {names[k]: int(total[:, k].sum()) for k in range(spec.num_classes)}
    same_frac = same_class / max(changed, 1)

    report = {
        "dataset": spec.name, "split": args.split, "pairs": len(ids), "pixels": n_pix,
        "unlabeled_pixels": ignored, "unlabeled_share": ignored / max(n_pix + ignored, 1),
        "files_with_errors": len(errors), "errors": errors[:50],
        "changed_ratio": changed / max(n_pix, 1),
        "unchanged_pixels": unchanged, "changed_pixels": changed,
        "footprint_disagreement_pixels": footprint, "footprint_disagreement_images": len(imgs_foot),
        "bcd_checked_images": len(bcd), "bcd_disagreement_pixels": int(sum(bcd)) if bcd else None,
        "bcd_disagreement_images": len(imgs_bcd),
        "same_class_change_pixels": same_class, "same_class_change_fraction_of_changed": same_frac,
        "same_class_change_images": len(imgs_same), "same_class_change_examples": imgs_same[:20],
        "class_pixels_t1": class_t1, "class_pixels_t2": class_t2,
        "transitions": transitions,
        "pair_histogram": total.tolist(),
    }
    out = Path(args.out or f"experiments/analysis/audit_{spec.name}_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print("\n=== label audit ===")
    print(f"files with errors            : {len(errors)}" + (f"  e.g. {errors[0]}" if errors else ""))
    print(f"unlabeled pixels (ignored)   : {report['unlabeled_share']:.2%} of all pixels")
    print(f"changed-pixel ratio          : {report['changed_ratio']:.4f} of labelled pixels")
    print(f"footprint disagreement       : {footprint} px in {len(imgs_foot)} images")
    if bcd:
        print(f"label_bcd disagreement       : {sum(bcd)} px in {len(imgs_bcd)} images")
    print(f"SAME-CLASS changes           : {same_class} px = {same_frac:.4%} of changed px, "
          f"in {len(imgs_same)} images")
    verdict = ("OK: 'unchanged <=> same class' holds (< 1% of changed pixels)" if same_frac < 0.01 else
               "ATTENTION: >= 1% same-class changes; use the general frame (same class does not imply unchanged)")
    print(f"  -> {verdict}")
    print("\ntop transitions (share of changed pixels):")
    for t in transitions[:12]:
        print(f"  {t['from']:>15} -> {t['to']:<15} {t['share_of_changed']:7.2%}")
    print(f"\nreport saved to {out}")


if __name__ == "__main__":
    main()
