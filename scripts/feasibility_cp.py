"""Offline analysis of conformal change certification with a cached VLM teacher (no training).

    python scripts/feasibility_cp.py --root ~/data/SECOND --cache experiments/vlm_cache/segearth_second

The labeled pairs are split once (seeded) into two disjoint halves:
  1. class sets: per-class thresholds t_c calibrated on the first half at level --alpha-cov,
     image-level by default (conformal risk control over pairs of the class miscoverage; classes
     in too few pairs share a pooled threshold) or pixel-level (--calibration pixel);
  2. certification: for each level alpha in --alphas, conformal risk control of the
     false-certification rate on the labelled UNCHANGED pixels of the second half gives the
     offset lam_hat (may be negative: smaller sets than the class sets; lam = -1 is
     post-classification comparison, PCC).
Evaluation on held-out pairs (labels used for analysis only): class coverage and set sizes, one
operating point per alpha (out-of-sample false-certification rate, recall, precision, PCC at
matched recall), and precision-recall curves of certification vs confidence-thresholded PCC.
Certified no-change (both dates' sets = the same single class), one operating point per level in
--alphas-nc: out-of-sample false no-change rate (truly changed pixels certified unchanged, rebuilds
included), share of unchanged pixels certified, precision; baseline "top-1 classes agree".

Outputs: console report; --out JSON (default experiments/analysis/feasibility_<ds>_<frac>_draw<d>_<calibration>.json),
the curves as CSV and a precision-recall plot (PNG, if matplotlib is installed) next to it.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from _common import ROOT  # noqa: F401

from certscd.constants import get_dataset_spec
from certscd.conformal.calibrate import calibrate
from certscd.conformal.evaluate import add_stats, pair_stats, summarize
from certscd.conformal.io import cache_path, feasibility_ids, load_probs
from certscd.data.datasets import build_dataset, has_official_val
from certscd.data.splits import fraction_tag


def _pct(x) -> str:
    return "  n/a" if x is None or not np.isfinite(x) else f"{100 * x:5.1f}"


def _plot(summary: dict, alphas, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    c, p = summary["curves"]["certified"], summary["curves"]["pcc"]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(np.array(c["recall"]) * 100, np.array(c["precision"]) * 100, label="certified (sweep of lam)")
    ax.plot(np.array(p["recall"]) * 100, np.array(p["precision"]) * 100, "--", label="PCC (sweep of confidence t)")
    for a in alphas:
        op = summary["operating_points"][str(a)]
        if np.isfinite(op["recall"]) and np.isfinite(op["precision"]):
            ax.plot(op["recall"] * 100, op["precision"] * 100, "o", color="k", ms=4)
            ax.annotate(f"α={a:g}", (op["recall"] * 100, op["precision"] * 100), textcoords="offset points",
                        xytext=(4, 4), fontsize=8)
    ax.set_xlabel("recall of changed pixels (%)")
    ax.set_ylabel("precision (%)")
    ax.set_xlim(0, 70)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", required=True, help="output directory of scripts/vlm_cache.py")
    ap.add_argument("--dataset", default="second", choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1 / 16)
    ap.add_argument("--eval-set", default="unlabeled", choices=["unlabeled", "val"],
                    help="val: the validation pairs (a dataset with its own val/ folder: those pairs, read from "
                         "--eval-cache, made by vlm_cache.py --split val)")
    ap.add_argument("--eval-cache", default=None, help="cache of the evaluation pairs (default: --cache)")
    ap.add_argument("--max-eval", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibration", default="image", choices=["image", "pixel"],
                    help="class-set calibration: risk control over pairs (image) or pooled pixels (pixel)")
    ap.add_argument("--alpha-cov", type=float, default=0.1, help="class-set miscoverage level")
    ap.add_argument("--min-class-pairs", type=int, default=0,
                    help="image-level: classes in fewer calibration pairs use the pooled threshold")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2],
                    help="false-certification levels (one operating point each)")
    ap.add_argument("--alphas-nc", type=float, nargs="*", default=[0.02, 0.05, 0.1],
                    help="false no-change levels of certified no-change (one operating point each)")
    ap.add_argument("--crc-share", type=float, default=0.5,
                    help="share of the labeled pairs used for the certification risk control")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    spec = get_dataset_spec(args.dataset)
    names = list(spec.lulc_classes)
    own_val = args.eval_set == "val" and has_official_val(spec.name)
    cal, ev = feasibility_ids(args.split_dir, spec.name, args.draw, args.fraction,
                              "unlabeled" if own_val else args.eval_set, args.max_eval, args.seed)
    if own_val:          # the dataset's own val/ folder (Hi-UCD mini): a seeded subset of its pairs, as above
        pool = sorted(build_dataset(spec.name, args.root, split="val", images_only=True).ids)
        random.Random(args.seed).shuffle(pool)
        ev = pool[:args.max_eval] if args.max_eval > 0 else pool
    eval_cache = args.eval_cache or args.cache
    missing = ([i for i in cal if not all(cache_path(args.cache, i, d).is_file() for d in (1, 2))]
               + [i for i in ev if not all(cache_path(eval_cache, i, d).is_file() for d in (1, 2))])
    if missing:
        raise SystemExit(f"{len(missing)} pairs missing from the cache (e.g. {missing[:3]}); run scripts/vlm_cache.py")
    ds = build_dataset(spec.name, args.root, split="train", ids=cal if own_val else cal + ev)
    ds_ev = build_dataset(spec.name, args.root, split="val", ids=ev) if own_val else ds

    def loader(dset, cache):
        def load(sid):
            lab1, lab2 = dset._load_labels(sid)
            change = dset.derive_change(lab1, lab2)          # 0 / 1, 255 = unlabeled
            changed = change == 1
            y1 = np.where(changed, lab1.astype(np.int64) - 1, -1)   # 0..N-1 on changed pixels, -1 unknown
            y2 = np.where(changed, lab2.astype(np.int64) - 1, -1)
            p1, p2 = (load_probs(cache_path(cache, sid, d)) for d in (1, 2))
            if p1.shape != (spec.num_lulc, *lab1.shape):
                raise SystemExit(f"{sid}: cached probabilities {p1.shape} do not match labels {lab1.shape}")
            return p1, p2, y1, y2, change
        return load
    load, load_ev = loader(ds, args.cache), loader(ds_ev, eval_cache)

    # ---- 1. class sets and 2. risk control of the false-certification rate ----
    try:
        cb = calibrate(load, cal, names, calibration=args.calibration, alpha_cov=args.alpha_cov,
                       alphas=args.alphas, crc_share=args.crc_share, seed=args.seed, alphas_nc=args.alphas_nc,
                       min_class_pairs=args.min_class_pairs)
    except ValueError as e:
        raise SystemExit(str(e))
    t, used_pooled, pooled, lam_hats = cb.thresholds, cb.used_pooled, cb.pooled, cb.lam_hats
    cal_cls, cal_crc, units = cb.class_pairs, cb.certification_pairs, cb.units
    unit_txt = f"{cb.unit_name} per class"

    # ---- 3. evaluation ----
    tot = None
    for sid in ev:
        tot = add_stats(tot, pair_stats(*load_ev(sid), t, lam_hats, cb.lam_ncs))
    s = summarize(tot, names, args.alphas, lam_hats, alphas_nc=args.alphas_nc, lam_ncs=cb.lam_ncs)

    print(f"{spec.name}: {len(cal)} labeled pairs ({fraction_tag(args.fraction)}, draw {args.draw}) = "
          f"{len(cal_cls)} for class sets + {len(cal_crc)} for certification; {len(ev)} evaluation pairs "
          f"({args.eval_set}); calibration: {args.calibration}-level, {unit_txt}: "
          + ", ".join(f"{n} {u}" for n, u in units.items()))
    print(f"\nclass sets (alpha_cov {args.alpha_cov:g}, target coverage >= {100 * (1 - args.alpha_cov):.0f}%): "
          f"coverage {100 * s['coverage']:.1f}%, mean set size {s['mean_set_size_changed']:.2f} on changed / "
          f"{s['mean_set_size_all']:.2f} overall")
    for c, nm in enumerate(names):
        flag = " (pooled threshold)" if used_pooled[c] else ""
        print(f"  {nm:>16}: threshold {t[c]:.3f}{flag}, coverage {100 * s['coverage_per_class'][nm]:.1f}%")

    print("\n alpha | lam_hat | false-cert/img (pooled) | recall (diff-class) | precision | PCC@matched | gain | "
          "trans.cov | singletons")
    for a in args.alphas:
        op = s["operating_points"][str(a)]
        pm = op["pcc_matched_recall"] or {"precision": float("nan")}
        gain = 100 * (op["precision"] - pm["precision"]) if np.isfinite(op["precision"]) else float("nan")
        lam = op["lam_hat"]
        print(f" {a:5g} | {lam:+7.3f} | {_pct(op['false_cert_rate_mean_image'])}% ({_pct(op['false_cert_rate_pooled'])}%) "
              f"       | {_pct(op['recall'])}% ({_pct(op['recall_diff_class'])}%)    | {_pct(op['precision'])}%   | "
              f"{_pct(pm['precision'])}%      | {gain:+5.1f} | {_pct(op['transition_coverage'])}%    | "
              f"{_pct(op['singleton_share'])}%")
    unreachable = [a for a, lam in zip(args.alphas, lam_hats) if not np.isfinite(lam)]
    if unreachable:
        n = len(cal_crc)
        print(f" alpha {', '.join(f'{a:g}' for a in unreachable)}: not attainable with {n} certification "
              f"pairs (the bound needs alpha > 1/(n+1) = {1 / (n + 1):.3f}); nothing is certified")
    print("\nprecision at recall      " + "  ".join(f"{float(r) * 100:>5.0f}%" for r in s["precision_at_recall"]))
    for key, lab in (("certified", "  certified (lam sweep) "), ("pcc", "  PCC (confidence sweep)")):
        print(lab + "  " + "  ".join(_pct(v[key]) + "%" for v in s["precision_at_recall"].values()))
    mp = s["mean_precision_recall_5_50"]
    print(f"  mean precision over recall 5-50%: certified {_pct(mp['certified'])}%, PCC {_pct(mp['pcc'])}%")
    if args.alphas_nc:
        print("\ncertified no-change (both sets = the same single class):")
        print(" alpha_nc | lam_hat | false no-change/img (pooled) | unchanged certified | precision | rebuilds certified")
        for a in args.alphas_nc:
            nc = s["nochange_points"][str(a)]
            print(f" {a:8g} | {nc['lam_hat']:+7.3f} | {_pct(nc['false_nochange_rate_mean_image'])}% "
                  f"({_pct(nc['false_nochange_rate_pooled'])}%)             | {_pct(nc['unchanged_recall'])}%"
                  f"              | {_pct(nc['precision'])}%   | {_pct(nc['rebuilds_certified_unchanged'])}%")
        b = s["nochange_top1_agree"]
        print(f"  baseline, top-1 classes agree: unchanged certified {_pct(b['unchanged_recall'])}%, precision "
              f"{_pct(b['precision'])}%, false no-change {_pct(b['false_nochange_rate_pooled'])}%")
    pp = s["pcc_plain"]
    print(f"\nteacher alone: top-1 accuracy on changed pixels {100 * s['teacher_top1_accuracy_changed']:.1f}%; "
          f"plain PCC recall {100 * pp['recall']:.1f}%, precision {100 * pp['precision']:.1f}%, false-change rate "
          f"{100 * pp['false_change_rate_pooled']:.1f}%; same-class share of changes "
          f"{100 * s['share_same_class_changes']:.2f}% (never certifiable)")

    out = Path(args.out or f"experiments/analysis/feasibility_{spec.name}_{fraction_tag(args.fraction)}_draw{args.draw}"
               f"_{args.calibration}" + (f"_mp{args.min_class_pairs}" if args.min_class_pairs > 0 else "") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"dataset": spec.name, "fraction": args.fraction, "draw": args.draw, "eval_set": args.eval_set,
              "calibration": args.calibration, "alpha_cov": args.alpha_cov, "alphas": args.alphas,
              "min_class_pairs": args.min_class_pairs,
              "alphas_nc": args.alphas_nc, "lam_ncs": cb.lam_ncs,
              "class_pairs": len(cal_cls), "certification_pairs": len(cal_crc), "evaluation_pairs": len(ev),
              "thresholds": {nm: float(v) for nm, v in zip(names, t)},
              "pooled_threshold": None if pooled is None else float(pooled),
              "classes_on_pooled_threshold": [nm for nm, u in zip(names, used_pooled) if u],
              "teacher_cache": str(args.cache), "eval_cache": str(eval_cache), "summary": s}
    out.write_text(json.dumps(report, indent=2, default=float))
    with open(out.with_suffix(".curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "parameter", "recall", "precision"])
        for lam, r, p in zip(s["curves"]["certified"]["lam"], s["curves"]["certified"]["recall"],
                             s["curves"]["certified"]["precision"]):
            w.writerow(["certified", lam, r, p])
        for tt, r, p in zip(s["curves"]["pcc"]["t"], s["curves"]["pcc"]["recall"], s["curves"]["pcc"]["precision"]):
            w.writerow(["pcc", tt, r, p])
    plotted = (not args.no_plot) and _plot(s, args.alphas, out.with_suffix(".pr.png"))
    print(f"\nsaved {out}, {out.with_suffix('.curves.csv').name}" + (f", {out.with_suffix('.pr.png').name}" if plotted else
                                                                     " (no plot: matplotlib not installed)"))


if __name__ == "__main__":
    main()
