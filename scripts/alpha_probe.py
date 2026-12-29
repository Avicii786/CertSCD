"""Offline test of the certification level alpha: no training.

For each alpha, the VLM certification is calibrated on the labeled pairs of (fraction, draw) exactly as
scripts/certify_pairs.py does (same function, settings and seed, so at the alpha of a finished run it
gives that run's offset), and applied to the VALIDATION pairs. The network of a finished run (its EMA
teacher) gives the B1 pseudo-labels on the same pairs: weak view = the plain images, softmax_perhead
rule at tau 0.95. The training code merges them with the certification (certscd/pseudo/merge.py),
and the merged targets are scored against the validation labels. Only validation labels are read; the
labels of the unlabeled pool are never used.

What it shows: per alpha, how many changes the VLM adds where the network is silent and how many of
them are right, how many of the network's "unchanged" labels it overrules and how often rightly, and
what that does to the change and class targets. What it cannot show: the SeK of a full run (the
network teacher changes during training, and how the student uses the targets is not captured).

    python scripts/alpha_probe.py --dataset second --root $SECOND --cache $CACHE \
        --fraction 0.0625 --draw 0 --min-class-pairs 20 --ckpt <best ckpt of B1> <best ckpt of ours>

(SECOND and JL1: the validation pairs are training-folder pairs, already in an --all-train cache.
A dataset with its own val/ folder needs scripts/vlm_cache.py --split val and --val-cache.)

Columns (percentages of all validation pixels unless said otherwise; row "-" = no VLM, B1's own targets):
  cert %, prec, FPR VLM-certified changes; share truly changed; false-certification rate = share of the
                    truly unchanged pixels that are certified. The guarantee is on FPR (<= alpha on
                    average over pairs), not on precision: with few changed pixels, precision can be low.
  added %, prec     certified changes where the network gives no change label -> the merge adds "changed"
  veto %, right     network "unchanged" overruled by a certified change -> target dropped; share truly changed
  target %, acc     pixels with a change target (0 or 1); share of them correct
  'chg' prec, rec   targets "changed": share truly changed; share of truly changed pixels that get one
  class acc         single-class targets on truly changed pixels with target "changed" (both dates)
  set %, in         VLM set-valued class targets on those slots; share holding the true class
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from _common import ROOT  # noqa: F401
from certify_pairs import set_bits

from certscd.constants import IGNORE_INDEX, get_dataset_spec
from certscd.conformal.calibrate import calibrate
from certscd.conformal.cp import disjoint_threshold, prediction_sets
from certscd.conformal.io import cache_path, load_probs
from certscd.data.datasets import build_dataset, has_official_val
from certscd.data.splits import fraction_tag, labeled_unlabeled_paths, read_ids, val_path
from certscd.engine import SCDModule
from certscd.losses.targets import gt_targets
from certscd.pseudo.merge import merge_certified
from certscd.pseudo.rules import make_pseudo_labels

KEYS = ("px", "cert", "cert_ok", "added", "added_ok", "veto", "veto_ok", "target", "target_ok",
        "pos", "pos_ok", "gt_chg", "rec_ok", "cls", "cls_ok", "slots", "sets", "sets_in")


def missing_pairs(cache, ids):
    return [i for i in ids if not all(cache_path(cache, i, d).is_file() for d in (1, 2))]


def count(pl, gt, cert, bits, n_cls) -> dict:
    """Counts of one batch for one row (cert None: no VLM)."""
    valid = gt["change"] != IGNORE_INDEX
    gt_chg = (gt["change"] == 1) & valid
    c = {k: 0 for k in KEYS}
    c["px"] = int(valid.sum())
    if cert is not None:
        cc = (cert == 1) & valid
        added, veto = cc & (pl.change == IGNORE_INDEX), cc & (pl.change == 0)
        c.update(cert=int(cc.sum()), cert_ok=int((cc & gt_chg).sum()),
                 added=int(added.sum()), added_ok=int((added & gt_chg).sum()),
                 veto=int(veto.sum()), veto_ok=int((veto & gt_chg).sum()))
        pl, _ = merge_certified(pl, cert, bits[0], bits[1], n_cls)
    tgt = (pl.change != IGNORE_INDEX) & valid
    pos = (pl.change == 1) & valid
    c.update(target=int(tgt.sum()), target_ok=int((tgt & (pl.change == gt["change"])).sum()),
             pos=int(pos.sum()), pos_ok=int((pos & gt_chg).sum()),
             gt_chg=int(gt_chg.sum()), rec_ok=int((gt_chg & (pl.change == 1)).sum()))
    for d, k in ((1, "sem1"), (2, "sem2")):
        slot = gt_chg & (pl.change == 1) & (gt[k] != IGNORE_INDEX)
        single = pl.single(d)
        has = slot & (single != IGNORE_INDEX)
        c["slots"] += int(slot.sum())
        c["cls"] += int(has.sum())
        c["cls_ok"] += int((has & (single == gt[k])).sum())
        vb = getattr(pl, f"bits{d}")
        if vb is not None:
            is_set = slot & (vb > 0)
            c["sets"] += int(is_set.sum())
            c["sets_in"] += int((is_set & (((vb >> gt[k].clamp(min=0)) & 1) == 1)).sum())
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", required=True, choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--cache", required=True, help="teacher cache holding the labeled (calibration) pairs")
    ap.add_argument("--val-cache", default=None,
                    help="teacher cache holding the validation pairs (default --cache; a dataset with its own val/ folder: "
                         "scripts/vlm_cache.py --split val)")
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--alpha-cov", type=float, default=0.1)
    ap.add_argument("--calibration", default="image", choices=["image", "pixel"])
    ap.add_argument("--min-class-pairs", type=int, default=0)
    ap.add_argument("--crc-share", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", nargs="+", required=True, help="best checkpoints of finished runs (network teachers)")
    ap.add_argument("--rule", default="softmax_perhead")
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")

    spec = get_dataset_spec(args.dataset)
    names, n_cls = list(spec.lulc_classes), spec.num_lulc
    val_cache = args.val_cache or args.cache
    lab_path, _ = labeled_unlabeled_paths(args.split_dir, spec.name, args.draw, args.fraction)
    cal = read_ids(lab_path)
    if has_official_val(spec.name):
        val_split, val_ids = "val", list(build_dataset(spec.name, args.root, split="val").ids)
        hint = f"python scripts/vlm_cache.py ... --dataset {spec.name} --split val --out <a new folder>"
    else:
        val_split, val_ids = "train", read_ids(val_path(args.split_dir, spec.name))
        hint = "the --all-train cache holds them"
    for what, cache, ids, h in (("labeled", args.cache, cal, "run scripts/vlm_cache.py --all-train"),
                                ("validation", val_cache, val_ids, hint)):
        miss = missing_pairs(cache, ids)
        if miss:
            raise SystemExit(f"{len(miss)} of {len(ids)} {what} pairs are missing from {cache} (e.g. {miss[:3]}): {h}")

    if val_cache != args.cache:          # both caches must come from the same teacher and prompts
        metas = [json.loads((Path(c) / "meta.json").read_text()) for c in (args.cache, val_cache)]
        differ = sorted(k for k in set(metas[0]) | set(metas[1]) if k not in ("pairs", "split")
                        and metas[0].get(k) != metas[1].get(k))
        if differ:
            raise SystemExit(f"{args.cache} and {val_cache} were made with different teacher settings: {differ}")

    # calibration on the labeled pairs, as scripts/certify_pairs.py (labels of labeled pairs only)
    cal_ds = build_dataset(spec.name, args.root, split="train", ids=cal)

    def load(sid):
        lab1, lab2 = cal_ds._load_labels(sid)
        change = cal_ds.derive_change(lab1, lab2)          # 0 / 1, 255 = unlabeled
        changed = change == 1
        y1 = np.where(changed, lab1.astype(np.int64) - 1, -1)
        y2 = np.where(changed, lab2.astype(np.int64) - 1, -1)
        return (load_probs(cache_path(args.cache, sid, 1)), load_probs(cache_path(args.cache, sid, 2)), y1, y2, change)

    cb = calibrate(load, cal, names, calibration=args.calibration, alpha_cov=args.alpha_cov, alphas=args.alphas,
                   crc_share=args.crc_share, seed=args.seed, alphas_nc=[], min_class_pairs=args.min_class_pairs)
    t = cb.thresholds
    alphas = [(a, lam) for a, lam in zip(args.alphas, cb.lam_hats) if np.isfinite(lam)]
    for a, lam in zip(args.alphas, cb.lam_hats):
        print(f"alpha {a:g}: offset {lam:+.3f}" if np.isfinite(lam) else
              f"alpha {a:g}: not attainable with {len(cb.certification_pairs)} certification pairs, skipped")
    print(f"calibrated on {len(cal)} labeled pairs; scoring on {len(val_ids)} validation pairs")

    def vlm_maps(sid):
        """Offset at which the pair's class sets become disjoint (certified iff > alpha's offset, compared
        in float64 as in certify_pairs.py) and the calibrated class sets of both dates as bitmasks."""
        p1, p2 = load_probs(cache_path(val_cache, sid, 1)), load_probs(cache_path(val_cache, sid, 2))
        return (disjoint_threshold(p1, p2, t), set_bits(prediction_sets(p1, t, 0.0)).astype(np.int64),
                set_bits(prediction_sets(p2, t, 0.0)).astype(np.int64))

    dev = torch.device(args.device)
    results = {}
    for ck in args.ckpt:
        ckpt = torch.load(ck, map_location="cpu", weights_only=False)
        norm = (ckpt.get("datamodule_hyper_parameters", {}) or {}).get("normalization", "dataset")
        module = SCDModule.load_from_checkpoint(ck, map_location="cpu", backbone_weights=None)
        if module.spec.name != spec.name:
            raise SystemExit(f"{ck} is a {module.spec.name} checkpoint, not {spec.name}")
        use_t = module._teacher_is_ready()
        net = (module.teacher if use_t else module.net).eval().to(dev)
        frame = module.hparams.get("frame", "general")
        ds = build_dataset(spec.name, args.root, split=val_split, ids=val_ids, normalization=norm)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        rows = {"-": {k: 0 for k in KEYS}, **{f"{a:g}": {k: 0 for k in KEYS} for a, _ in alphas}}
        with torch.no_grad():
            for batch in loader:
                x1, x2 = batch["img_t1"].to(dev), batch["img_t2"].to(dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    logits = net(x1, x2)
                logits = {k: v.float() for k, v in logits.items()}
                pl, _ = make_pseudo_labels(args.rule, logits, args.tau, frame=frame)
                gt = gt_targets(batch["label_t1"].to(dev), batch["label_t2"].to(dev), batch["change"].to(dev), n_cls)
                maps = [vlm_maps(s) for s in batch["name"]]
                lamstar = torch.from_numpy(np.stack([m[0] for m in maps]).astype(np.float64)).to(dev)
                bits = [torch.from_numpy(np.stack([m[d] for m in maps])).to(dev) for d in (1, 2)]
                if lamstar.shape != pl.change.shape:
                    raise SystemExit(f"VLM maps {tuple(lamstar.shape)} and network output {tuple(pl.change.shape)} differ")
                for key, c in (("-", count(pl, gt, None, None, n_cls)),
                               *((f"{a:g}", count(pl, gt, (lamstar > lam).long(), bits, n_cls)) for a, lam in alphas)):
                    for k in KEYS:
                        rows[key][k] += c[k]
        name = Path(ck).parent.parent.parent.name
        results[name] = {"checkpoint": ck, "model": "EMA teacher" if use_t else "network", "rows": rows}

        def pct(a, b):
            return f"{100 * a / b:6.2f}" if b else "     -"

        print(f"\n{name} ({results[name]['model']}, {args.rule} tau {args.tau:g})")
        print("alpha |  cert %   prec    FPR | added %   prec |  veto %  right | target %    acc | 'chg' prec    rec "
              "| class acc |  set %     in")
        for key, r in rows.items():
            vl = key != "-"
            print(f"{key:>5} | " + (f"{pct(r['cert'], r['px'])} {pct(r['cert_ok'], r['cert'])} "
                                    f"{pct(r['cert'] - r['cert_ok'], r['px'] - r['gt_chg'])} | "
                                    f"{pct(r['added'], r['px'])} {pct(r['added_ok'], r['added'])} | "
                                    f"{pct(r['veto'], r['px'])} {pct(r['veto_ok'], r['veto'])} | " if vl else
                                    f"{'':>20} | {'':>14} | {'':>14} | ")
                  + f"{pct(r['target'], r['px'])} {pct(r['target_ok'], r['target'])} | "
                  + f"    {pct(r['pos_ok'], r['pos'])} {pct(r['rec_ok'], r['gt_chg'])} | "
                  + f"   {pct(r['cls_ok'], r['cls'])} | {pct(r['sets'], r['slots'])} {pct(r['sets_in'], r['sets'])}")

    out = Path(args.out or f"experiments/analysis/alpha_probe_{spec.name}_{fraction_tag(args.fraction)}_draw{args.draw}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": spec.name, "fraction": args.fraction, "draw": args.draw,
                               "alpha_cov": args.alpha_cov, "min_class_pairs": args.min_class_pairs,
                               "offsets": {f"{a:g}": lam for a, lam in zip(args.alphas, cb.lam_hats)},
                               "validation_pairs": len(val_ids), "results": results}, indent=2, default=float))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
