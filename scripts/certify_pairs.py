"""Certify the unlabeled pairs of one split with the cached VLM teacher, for training.

    # ours: calibrated certification (same calibration as scripts/feasibility_cp.py)
    python scripts/certify_pairs.py --root $SECOND --cache $CACHE --fraction 0.0625 --draw 0 --alpha 0.1
    # row 3 of the main table: raw VLM labels, no calibration (post-classification comparison)
    python scripts/certify_pairs.py --root $SECOND --cache $CACHE --fraction 0.0625 --draw 0 --mode pcc

conformal: calibration on the LABELED pairs of (fraction, draw): class sets at --alpha-cov, conformal
           risk control of the false-certification rate at --alpha (see certscd/conformal/calibrate.py).
           A pixel is certified as changed when the class sets of its two dates are disjoint at the
           calibrated offset; its class sets are the calibrated sets (offset 0).
pcc:       no calibration: "changed" where the teacher's top-1 classes differ; sets = the top-1 class.

--alpha-nc (conformal only) adds certified NO-change: both dates' class sets are the same single
           class, with risk control of the share of truly changed pixels certified unchanged at
           level --alpha-nc (same-class rebuilds count as errors).

For every UNLABELED pair of the split, writes <out>/<pair id>.npy, (3, H, W), uint8 for up to 8 classes
and uint16 for 9-16 classes (Hi-UCD mini):
    [0] certification: 0 none, 1 certified change, 2 certified no-change (only with --alpha-nc)
    [1] class-set bitmask at t1   [2] class-set bitmask at t2
(bit c set = class c in the set). Only the teacher's probabilities of unlabeled pairs are read, never
their labels. meta.json records the split and the calibration; training refuses maps of another split.

The teacher cache must cover the unlabeled pairs: scripts/vlm_cache.py --all-train.
Default output: <cache>/../certified/<dataset>_<mode>[_a<alpha>][_pixel][_mp<m>][_nc<alpha_nc>]_<fraction>_draw<draw>
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from _common import ROOT  # noqa: F401

from certscd.constants import MAX_SET_CLASSES, get_dataset_spec
from certscd.conformal.calibrate import calibrate
from certscd.conformal.cp import disjoint_threshold, prediction_sets, singleton_agreement_threshold
from certscd.conformal.io import cache_path, load_probs
from certscd.data.datasets import build_dataset
from certscd.data.splits import fraction_tag, labeled_unlabeled_paths, read_ids


def set_bits(sets: np.ndarray) -> np.ndarray:
    """(N, H, W) bool membership -> (H, W) bitmask (bit c = class c): uint8 for N <= 8 (SECOND:
    the files are unchanged), uint16 for N <= 16 (Hi-UCD mini)."""
    n = sets.shape[0]
    if n > MAX_SET_CLASSES:
        raise ValueError(f"{n} classes: the bitmask holds at most {MAX_SET_CLASSES}")
    weights = (1 << np.arange(n, dtype=np.int64))[:, None, None]
    return (sets.astype(np.int64) * weights).sum(0).astype(np.uint8 if n <= 8 else np.uint16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", required=True, help="teacher cache of scripts/vlm_cache.py (all training pairs)")
    ap.add_argument("--dataset", default="second", choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--draw", type=int, required=True)
    ap.add_argument("--mode", default="conformal", choices=["conformal", "pcc"])
    ap.add_argument("--alpha", type=float, default=0.1, help="false-certification level (conformal)")
    ap.add_argument("--alpha-cov", type=float, default=0.1, help="class-set miscoverage level (conformal)")
    ap.add_argument("--alpha-nc", type=float, default=None,
                    help="false no-change level of certified no-change (conformal; off if not given)")
    ap.add_argument("--calibration", default="image", choices=["image", "pixel"])
    ap.add_argument("--min-class-pairs", type=int, default=0,
                    help="image-level: classes in fewer calibration pairs use the pooled threshold (0: only when "
                         "no finite class threshold exists)")
    ap.add_argument("--crc-share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    spec = get_dataset_spec(args.dataset)
    if args.alpha_nc is not None and args.mode != "conformal":
        raise SystemExit("--alpha-nc needs --mode conformal")
    if spec.num_lulc > MAX_SET_CLASSES:
        raise SystemExit(f"class-set bitmasks hold at most {MAX_SET_CLASSES} classes")
    names = list(spec.lulc_classes)
    lab_path, unl_path = labeled_unlabeled_paths(args.split_dir, spec.name, args.draw, args.fraction)
    cal, unl = read_ids(lab_path), read_ids(unl_path)
    missing = [i for i in cal + unl if not all(cache_path(args.cache, i, d).is_file() for d in (1, 2))]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(cal) + len(unl)} pairs are missing from the teacher cache "
                         f"(e.g. {missing[:3]}); run scripts/vlm_cache.py --all-train with --out {args.cache}")
    tag = f"{spec.name}_{args.mode}" + (f"_a{args.alpha:g}" if args.mode == "conformal" else "")
    if args.mode == "conformal" and args.calibration != "image":
        tag += f"_{args.calibration}"
    if args.mode == "conformal" and args.calibration == "image" and args.min_class_pairs > 0:
        tag += f"_mp{args.min_class_pairs}"
    if args.alpha_nc is not None:
        tag += f"_nc{args.alpha_nc:g}"
    out = Path(args.out or Path(args.cache).parent / "certified" / f"{tag}_{fraction_tag(args.fraction)}_draw{args.draw}")
    out.mkdir(parents=True, exist_ok=True)

    meta = {"dataset": spec.name, "fraction": args.fraction, "draw": args.draw, "mode": args.mode,
            "classes": names, "labeled_pairs": len(cal), "unlabeled_pairs": len(unl), "teacher_cache": str(args.cache)}
    teacher_meta = Path(args.cache) / "meta.json"
    if teacher_meta.is_file():
        meta["teacher"] = json.loads(teacher_meta.read_text())
    t = lam = lam_nc = None
    if args.mode == "conformal":
        ds = build_dataset(spec.name, args.root, split="train", ids=cal)     # labels of LABELED pairs only

        def load(sid):
            lab1, lab2 = ds._load_labels(sid)
            change = ds.derive_change(lab1, lab2)          # 0 / 1, 255 = unlabeled
            changed = change == 1
            y1 = np.where(changed, lab1.astype(np.int64) - 1, -1)
            y2 = np.where(changed, lab2.astype(np.int64) - 1, -1)
            return (load_probs(cache_path(args.cache, sid, 1)), load_probs(cache_path(args.cache, sid, 2)),
                    y1, y2, change)

        try:
            cb = calibrate(load, cal, names, calibration=args.calibration, alpha_cov=args.alpha_cov,
                           alphas=[args.alpha], crc_share=args.crc_share, seed=args.seed,
                           alphas_nc=[] if args.alpha_nc is None else [args.alpha_nc],
                           min_class_pairs=args.min_class_pairs)
        except ValueError as e:
            raise SystemExit(str(e))
        t, lam = cb.thresholds, cb.lam_hats[0]
        n_crc = len(cb.certification_pairs)
        if not np.isfinite(lam):
            raise SystemExit(f"alpha {args.alpha} is not attainable with {n_crc} certification "
                             f"pairs (needs alpha > {1 / (n_crc + 1):.3f})")
        if args.alpha_nc is not None:
            lam_nc = cb.lam_ncs[0]
            if not np.isfinite(lam_nc):
                raise SystemExit(f"alpha_nc {args.alpha_nc} is not attainable with {n_crc} certification "
                                 f"pairs (needs alpha_nc > {1 / (n_crc + 1):.3f})")
            meta.update(alpha_nc=args.alpha_nc, lam_nc=lam_nc)
        meta.update(alpha=args.alpha, alpha_cov=args.alpha_cov, calibration=args.calibration,
                    min_class_pairs=args.min_class_pairs,
                    crc_share=args.crc_share, seed=args.seed, lam_hat=lam,
                    thresholds={nm: float(v) for nm, v in zip(names, t)},
                    classes_on_pooled_threshold=[nm for nm, u in zip(names, cb.used_pooled) if u],
                    class_pairs=len(cb.class_pairs), certification_pairs=len(cb.certification_pairs))
        if lam_nc is not None:
            print(f"no-change offset {lam_nc:+.3f} (alpha_nc {args.alpha_nc:g})")
        pooled_names = [nm for nm, u in zip(names, cb.used_pooled) if u]
        print(f"calibrated on {len(cal)} labeled pairs: offset {lam:+.3f}; thresholds "
              + ", ".join(f"{nm} {v:.3f}" for nm, v in zip(names, t))
              + (f"; on the pooled threshold: {', '.join(pooled_names)}" if pooled_names else ""))

    t0 = time.time()
    cert_px = nc_px = total_px = 0
    set_sizes = np.zeros(2)
    for k, sid in enumerate(unl):
        p1, p2 = load_probs(cache_path(args.cache, sid, 1)), load_probs(cache_path(args.cache, sid, 2))
        if args.mode == "conformal":
            cert = disjoint_threshold(p1, p2, t) > lam
            s1, s2 = prediction_sets(p1, t, 0.0), prediction_sets(p2, t, 0.0)
        else:
            a1, a2 = p1.argmax(0), p2.argmax(0)
            cert = a1 != a2
            s1 = np.arange(p1.shape[0])[:, None, None] == a1[None]
            s2 = np.arange(p2.shape[0])[:, None, None] == a2[None]
        code = cert.astype(np.uint8)
        if lam_nc is not None:
            nochange = singleton_agreement_threshold(p1, p2, t) > lam_nc
            if bool((nochange & cert).any()):
                raise RuntimeError(f"{sid}: a pixel certified both changed and unchanged")
            code[nochange] = 2
            nc_px += int(nochange.sum())
        np.save(out / f"{sid}.npy", np.stack([code, set_bits(s1), set_bits(s2)]))
        cert_px += int(cert.sum())
        total_px += cert.size
        set_sizes += [s1.sum(0)[cert].sum(), s2.sum(0)[cert].sum()]
        if (k + 1) % 500 == 0 or k == len(unl) - 1:
            print(f"{k + 1}/{len(unl)} pairs ({time.time() - t0:.0f} s)")
    meta["certified_fraction"] = cert_px / max(total_px, 1)
    if lam_nc is not None:
        meta["certified_nochange_fraction"] = nc_px / max(total_px, 1)
    meta["mean_set_size_on_certified"] = float(set_sizes.sum() / max(2 * cert_px, 1))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    nc_txt = (f", {100 * meta['certified_nochange_fraction']:.2f}% certified unchanged" if lam_nc is not None else "")
    print(f"{args.mode}: {100 * meta['certified_fraction']:.2f}% of unlabeled pixels certified as changed{nc_txt}, mean "
          f"class-set size {meta['mean_set_size_on_certified']:.2f} on the changed ones\nmaps: {out}")


if __name__ == "__main__":
    main()
