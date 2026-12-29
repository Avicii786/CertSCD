"""Write the validation split and the nested labeled/unlabeled draws.

    python scripts/make_splits.py --dataset second --root ~/data/SECOND
    python scripts/make_splits.py --dataset jl1 --root ~/data/JL1

SECOND and JL1 (no usable official val): val.txt is carved ONCE from the official train ids
with --val-seed (default 0) and shared by all draws. A dataset with its own val/
folder uses it instead, so the whole train split is the pool.

Writes splits/<dataset>/val.txt (SECOND, JL1) and splits/<dataset>/draw<d>/{labeled,unlabeled}_<tag>.txt.
Refuses to overwrite an existing val.txt (results depend on it) unless --force.

--cover-classes applies the re-draw rule of scripts/split_coverage.py: the semantic heads are trained
per date, so a draw whose smallest labeled subset (1/16) misses a land-cover class at t1 or t2 (among the
classes present in the pool) is drawn again with the next shuffle seed (draw_seed(d, 1), (d, 2), ...)
until none is missing. The draws are nested, so the larger subsets then hold every class too. A draw
that already covers every class keeps its first seed, so its files do not change. The seed used and the
rejected seeds are written to draw<d>/draw_seed.json. Needs the labels (per-pair histograms, cached in
splits/<dataset>/pair_histograms.npz).

--cover-min-pairs K limits the rule to the classes found (on changed pixels, at that date) in at least
K pairs of the pool; rarer classes may be missing from 1/16. Default 0: every class present in the pool
(SECOND, JL1). Hi-UCD mini uses 20, the threshold of the rare-class calibration rule: water, green
house and bridge are in fewer than 10 of its 1,200 training patches, and requiring them would amount to
choosing the labeled set by hand.
"""

import argparse
import json

from _common import official_train_ids

from certscd.constants import get_dataset_spec
from certscd.data.datasets import has_official_val
from certscd.data.splits import (
    FRACTIONS,
    carve_validation,
    draw_dir,
    draw_seed,
    make_nested_splits,
    read_ids,
    val_path,
    verify_splits,
    write_ids,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--root", required=True, help="dataset root (contains train/, test/, ...)")
    ap.add_argument("--out-dir", default="splits")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--n-val", type=int, default=None, help="exact validation size (overrides fraction)")
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--force", action="store_true", help="overwrite an existing val.txt")
    ap.add_argument("--cover-classes", action="store_true",
                    help="re-draw until 1/16 holds every land-cover class at both dates (see above)")
    ap.add_argument("--cover-min-pairs", type=int, default=0,
                    help="with --cover-classes: require only classes in at least this many pool pairs (per date)")
    ap.add_argument("--max-redraws", type=int, default=999)
    ap.add_argument("--workers", type=int, default=4, help="for the label histograms (--cover-classes)")
    args = ap.parse_args()

    ds = get_dataset_spec(args.dataset).name
    ids = official_train_ids(ds, args.root)
    assert len(ids) == len(set(ids)), "duplicate ids in the train split"
    print(f"dataset {ds}: {len(ids)} official train pairs")

    val: list[str] = []
    if not has_official_val(ds):
        vp = val_path(args.out_dir, ds)
        val, pool = carve_validation(ids, val_fraction=args.val_fraction, seed=args.val_seed, n_val=args.n_val)
        if vp.is_file() and not args.force:
            existing = read_ids(vp)
            if sorted(existing) != sorted(val):
                raise SystemExit(f"{vp} exists and differs from what these settings produce. "
                                 f"Results depend on it; use --force only if you mean to change it.")
        write_ids(vp, val)
        print(f"val  : {len(val)} pairs ({len(val) / len(ids):.1%} of train), seed {args.val_seed} -> {vp}")
    else:
        pool = list(ids)
        print(f"val  : the dataset folder's own val split (no carving)")
    print(f"pool : {len(pool)} pairs")

    missing_of = None
    if args.cover_classes:
        from pathlib import Path
        from split_coverage import load_or_compute

        from certscd.data.datasets import build_dataset
        spec = get_dataset_spec(ds)
        hists = load_or_compute(build_dataset(ds, args.root, split="train"),
                                Path(args.out_dir) / ds / "pair_histograms.npz", args.workers)
        lulc = range(1, spec.num_classes)
        pairs_t1 = {c: sum(int(hists[i][c, 1:].sum() > 0) for i in pool) for c in lulc}
        pairs_t2 = {c: sum(int(hists[i][1:, c].sum() > 0) for i in pool) for c in lulc}
        k = max(1, args.cover_min_pairs)
        need = ([("t1", c) for c in lulc if pairs_t1[c] >= k] + [("t2", c) for c in lulc if pairs_t2[c] >= k])
        skipped = ([f"t1:{spec.classes[c]} ({pairs_t1[c]})" for c in lulc if 0 < pairs_t1[c] < k]
                   + [f"t2:{spec.classes[c]} ({pairs_t2[c]})" for c in lulc if 0 < pairs_t2[c] < k])
        print(f"coverage rule: {len(need)} class-date slots required"
              + (f"; not required (in fewer than {k} pool pairs): {skipped}" if skipped else ""))

        def missing_of(labeled):
            tot = sum(hists[i] for i in labeled)
            return [f"{t}:{spec.classes[c]}" for t, c in need
                    if (tot[c, 1:].sum() if t == "t1" else tot[1:, c].sum()) == 0]

    for d in args.draws:
        attempt, rejected = 0, []
        splits = make_nested_splits(pool, d, seed=draw_seed(d, attempt))
        if missing_of is not None:
            smallest = FRACTIONS[0][0]
            while missing_of(splits[smallest][0]):
                rejected.append({"seed": draw_seed(d, attempt), "missing": missing_of(splits[smallest][0])})
                attempt += 1
                if attempt > args.max_redraws:
                    raise SystemExit(f"draw {d}: no shuffle among {attempt} seeds covers every class at "
                                     f"{smallest}; nothing written for this draw")
                splits = make_nested_splits(pool, d, seed=draw_seed(d, attempt))
            print(f"draw {d}: seed {draw_seed(d, attempt)}, every {'required ' if skipped else ''}class at both dates at {smallest}"
                  + (f" after {attempt} re-draw(s); first rejected seed missed {rejected[0]['missing']}"
                     if attempt else " (first seed, no re-draw)"))
        verify_splits(splits, pool, val)
        out = draw_dir(args.out_dir, ds, d)
        if missing_of is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / "draw_seed.json").write_text(json.dumps(
                {"seed": draw_seed(d, attempt), "redraws": attempt, "rule": "every land-cover class at t1 and t2 "
                 "among the labeled changed pixels of the smallest subset",
                 "cover_min_pairs": args.cover_min_pairs, "required": [f"{t}:{spec.classes[c]}" for t, c in need],
                 "rejected": rejected}, indent=2))
        for tag, (lab, unl) in splits.items():
            write_ids(out / f"labeled_{tag}.txt", lab)
            write_ids(out / f"unlabeled_{tag}.txt", unl)
        sizes = "  ".join(f"{tag}: {len(splits[tag][0])}/{len(splits[tag][1])}" for tag, _ in FRACTIONS)
        print(f"draw {d} -> {out}   labeled/unlabeled  {sizes}")
    print("done: nesting, partition and val-disjointness verified.")


if __name__ == "__main__":
    main()
