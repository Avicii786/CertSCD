"""Cut the original Hi-UCD mini release into 512 x 512 patches, in the folder layout certscd reads.

    python scripts/prepare_hiucd_mini.py \
        --src /path/to/Hi-UCD_mini \
        --out data/HiUCD_mini_512

Source (the release as downloaded; <z> is its single sub-folder, "9"):
    <src>/<split>/image/<y1>/<z>/<name>.png              first date, RGB, 1024 x 1024
    <src>/<split>/image/<y2>/<z>/<name>.png              second date
    <src>/<split>/mask_merge/<y1>_<y2>/<z>/<name>.png    3 channels: t1 class, t2 class, change
        class 0 unlabeled, 1 water, 2 grass, 3 building, 4 green house, 5 road, 6 bridge, 7 others,
        8 bare land, 9 woodland; change 0 unlabeled, 1 no change, 2 change
    train and val: 2017 -> 2018; test: 2018 -> 2019.

Output, per split (train, val, test). Every image is cut into non-overlapping 512 x 512 patches named
<name>_<row>_<col>:
    im1/, im2/          the two dates (RGB png, pixels unchanged)
    label1/, label2/    class on changed pixels (1..9), 0 = no change, 255 = ignore (8-bit png)
    label/              change: 0 no change, 1 change, 255 ignore
    mask/               the release's 3-channel label patch, unchanged. It keeps the classes of
                        unchanged pixels, which the training code does not read.
plus patches.csv (patch, split, source image, row, col, dates, labeled and changed share) and
prepare_report.json (the rules and every count printed).

Rules:
  * change = 255 where the release's change channel is 0 (unlabeled), 0 where it is 1, 1 where it is 2;
  * label_d = 0 where no change; the release's class where changed and that class is 1..9; 255 elsewhere
    (unlabeled pixels, and changed pixels whose class at that date is unlabeled);
  * classes on unchanged pixels are not used, as on SECOND and JL1 where they do not exist.
Stops on: missing or extra files, image sizes that are not a multiple of the patch size, dates or mask of
different sizes, values out of range, or an output folder that already has files in it.
"""

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("water", "grass", "building", "green house", "road", "bridge", "others", "bare land", "woodland")
N = len(CLASSES)
IGNORE = 255
SPLITS = ("train", "val", "test")
OUT_DIRS = ("im1", "im2", "label1", "label2", "label", "mask")
COUNTS = ("px", "unlabeled", "no_change", "change",
          "no_change_classes_differ", "change_t1_class_unlabeled", "change_t2_class_unlabeled",
          "change_same_class", "unlabeled_with_class")


def die(msg: str) -> None:
    sys.exit(f"STOP: {msg}")


def one_subfolder(p: Path) -> Path:
    subs = sorted(d for d in p.iterdir() if d.is_dir()) if p.is_dir() else []
    if len(subs) != 1:
        die(f"{p}: expected exactly one sub-folder, found {[d.name for d in subs]}")
    return subs[0]


def find_split(src: Path, split: str) -> dict:
    """Folders of one split: the two image folders and the mask folder."""
    img = src / split / "image"
    years = sorted(d.name for d in img.iterdir() if d.is_dir()) if img.is_dir() else []
    if len(years) != 2:
        die(f"{img}: expected two date folders, found {years}")
    y1, y2 = years
    mask = src / split / "mask_merge" / f"{y1}_{y2}"
    if not mask.is_dir():
        die(f"{mask} not found")
    d = {"y1": y1, "y2": y2, "im1": one_subfolder(img / y1), "im2": one_subfolder(img / y2),
         "mask": one_subfolder(mask)}
    names = {k: sorted(p.stem for p in d[k].glob("*.png")) for k in ("im1", "im2", "mask")}
    for k in ("im2", "mask"):
        if names[k] != names["im1"]:
            a, b = set(names["im1"]), set(names[k])
            die(f"{split}: {k} and im1 differ: only in im1 {sorted(a - b)[:5]}, only in {k} {sorted(b - a)[:5]}")
    if not names["im1"]:
        die(f"{split}: no images in {d['im1']}")
    d["names"] = names["im1"]
    return d


def read(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im)


def convert(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Release mask (H, W, 3) -> change, label1, label2 (uint8) by the rules of the module docstring."""
    c1, c2, ch = mask[..., 0], mask[..., 1], mask[..., 2]
    change = np.full(ch.shape, IGNORE, np.uint8)
    change[ch == 1] = 0
    change[ch == 2] = 1
    labs = []
    for c in (c1, c2):
        lab = np.full(ch.shape, IGNORE, np.uint8)
        lab[ch == 1] = 0
        ok = (ch == 2) & (c >= 1) & (c <= N)
        lab[ok] = c[ok]
        labs.append(lab)
    return change, labs[0], labs[1]


def counts_of(mask: np.ndarray) -> dict:
    c1, c2, ch = (mask[..., k].astype(np.int64) for k in range(3))
    chg, nc, unl = ch == 2, ch == 1, ch == 0
    return {"px": int(ch.size), "unlabeled": int(unl.sum()), "no_change": int(nc.sum()), "change": int(chg.sum()),
            "no_change_classes_differ": int((nc & (c1 != c2)).sum()),
            "change_t1_class_unlabeled": int((chg & (c1 == 0)).sum()),
            "change_t2_class_unlabeled": int((chg & (c2 == 0)).sum()),
            "change_same_class": int((chg & (c1 == c2) & (c1 > 0)).sum()),
            "unlabeled_with_class": int((unl & ((c1 > 0) | (c2 > 0))).sum())}


def work(job: tuple) -> dict:
    split, name, d, out, patch = job
    im1, im2, mask = read(d["im1"] / f"{name}.png"), read(d["im2"] / f"{name}.png"), read(d["mask"] / f"{name}.png")
    for nm, a in (("im1", im1), ("im2", im2), ("mask", mask)):
        if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
            return {"error": f"{split}/{name} {nm}: shape {a.shape}, dtype {a.dtype}; expected (H, W, 3) uint8"}
    if not (im1.shape == im2.shape == mask.shape):
        return {"error": f"{split}/{name}: sizes differ: im1 {im1.shape}, im2 {im2.shape}, mask {mask.shape}"}
    h, w = im1.shape[:2]
    if h % patch or w % patch:
        return {"error": f"{split}/{name}: size {h} x {w} is not a multiple of {patch}"}
    if mask[..., :2].max() > N or mask[..., 2].max() > 2:
        return {"error": f"{split}/{name}: mask values out of range (classes {np.unique(mask[..., :2]).tolist()}, "
                         f"change {np.unique(mask[..., 2]).tolist()})"}
    change, lab1, lab2 = convert(mask)
    rows, cls = [], np.zeros((2, N + 1), np.int64)   # per date: changed pixels and patches containing each class
    cls_patches = np.zeros((2, N + 1), np.int64)
    for r in range(h // patch):
        for c in range(w // patch):
            sl = (slice(r * patch, (r + 1) * patch), slice(c * patch, (c + 1) * patch))
            pid = f"{name}_{r}_{c}"
            arrays = {"im1": im1[sl], "im2": im2[sl], "label1": lab1[sl], "label2": lab2[sl],
                      "label": change[sl], "mask": mask[sl]}
            for k, a in arrays.items():
                Image.fromarray(np.ascontiguousarray(a)).save(out / split / k / f"{pid}.png")
            ch = change[sl]
            for di, lab in enumerate((lab1[sl], lab2[sl])):
                b = np.bincount(lab[(lab >= 1) & (lab <= N)].ravel(), minlength=N + 1)
                cls[di] += b
                cls_patches[di] += b > 0
            rows.append({"patch": pid, "split": split, "source": name, "row": r, "col": c,
                         "date1": d["y1"], "date2": d["y2"],
                         "labeled_share": round(float((ch != IGNORE).mean()), 6),
                         "changed_share": round(float((ch == 1).mean()), 6)})
    return {"rows": rows, "counts": counts_of(mask), "cls": cls, "cls_patches": cls_patches}


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:6.2f}%" if b else "    -  "


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the release folder (with train/ val/ test/)")
    ap.add_argument("--out", required=True, help="new folder for the patches (must be empty or absent)")
    ap.add_argument("--patch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    src, out = Path(args.src).expanduser(), Path(args.out).expanduser()
    if out.resolve() == src.resolve() or src.resolve() in out.resolve().parents:
        die("--out must not be the release folder or inside it")
    if out.exists() and any(out.iterdir()):
        die(f"{out} already has files in it: delete it or choose another --out")

    found = {s: find_split(src, s) for s in SPLITS}
    for s, d in found.items():
        print(f"{s}: {len(d['names'])} images, {d['y1']} -> {d['y2']}  ({d['mask']})")
    for s in SPLITS:
        for k in OUT_DIRS:
            (out / s / k).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    jobs = [(s, n, found[s], out, args.patch) for s in SPLITS for n in found[s]["names"]]
    per = {s: {"rows": [], "counts": dict.fromkeys(COUNTS, 0), "cls": np.zeros((2, N + 1), np.int64),
               "cls_patches": np.zeros((2, N + 1), np.int64)} for s in SPLITS}
    with Pool(max(1, args.workers)) as pool:
        for k, (job, res) in enumerate(zip(jobs, pool.imap(work, jobs, chunksize=4))):
            if "error" in res:
                pool.terminate()
                die(res["error"] + f"\n(partial output in {out}: delete it before running again)")
            p = per[job[0]]
            p["rows"] += res["rows"]
            for key in COUNTS:
                p["counts"][key] += res["counts"][key]
            p["cls"] += res["cls"]
            p["cls_patches"] += res["cls_patches"]
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(jobs)} images ({time.time() - t0:.0f} s)", flush=True)

    rows = [r for s in SPLITS for r in per[s]["rows"]]
    with open(out / "patches.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nwritten to {out} in {time.time() - t0:.0f} s\n")
    print(f"{'split':6s} {'images':>6s} {'patches':>7s} | {'unlabeled':>9s} {'no change':>9s} {'change':>8s} "
          f"| patches: {'no label':>8s} {'no change px':>12s}")
    for s in SPLITS:
        c, pr = per[s]["counts"], per[s]["rows"]
        print(f"{s:6s} {len(found[s]['names']):6d} {len(pr):7d} | {pct(c['unlabeled'], c['px']):>9s} "
              f"{pct(c['no_change'], c['px']):>9s} {pct(c['change'], c['px']):>8s} | "
              f"{sum(r['labeled_share'] == 0 for r in pr):>17d} {sum(r['changed_share'] == 0 for r in pr):>12d}")
    print("\nchecks (pixels; share of the pixels named):")
    for s in SPLITS:
        c = per[s]["counts"]
        print(f"  {s}: unchanged with different classes {c['no_change_classes_differ']} "
              f"({pct(c['no_change_classes_differ'], c['no_change']).strip()} of unchanged); "
              f"changed with unlabeled class t1 {c['change_t1_class_unlabeled']}, t2 {c['change_t2_class_unlabeled']} "
              f"({pct(c['change_t1_class_unlabeled'] + c['change_t2_class_unlabeled'], 2 * c['change']).strip()} of changed slots); "
              f"same-class changes {pct(c['change_same_class'], c['change']).strip()} of changed; "
              f"unlabeled pixels with a class {c['unlabeled_with_class']}")
    n_train = len(per["train"]["rows"])
    cls, cp = per["train"]["cls"], per["train"]["cls_patches"]
    print(f"\ntraining patches ({n_train}): classes on changed pixels")
    print(f"  {'class':<14s} {'share t1':>9s} {'share t2':>9s} {'patches t1':>11s} {'patches t2':>11s}")
    for i, nm in enumerate(CLASSES, start=1):
        print(f"  {i} {nm:<12s} {pct(cls[0, i], cls[0].sum()):>9s} {pct(cls[1, i], cls[1].sum()):>9s} "
              f"{cp[0, i]:>11d} {cp[1, i]:>11d}")

    report = {"src": str(src), "out": str(out), "patch": args.patch, "date": time.strftime("%Y-%m-%d"),
              "classes": list(CLASSES), "ignore": IGNORE,
              "rules": ["change: release 0 -> 255, 1 -> 0, 2 -> 1",
                        "label_d: 0 on no change; release class 1..9 on change; 255 elsewhere",
                        "classes on unchanged pixels: kept in mask/, not used"],
              "splits": {s: {"dates": [found[s]["y1"], found[s]["y2"]], "images": len(found[s]["names"]),
                             "patches": len(per[s]["rows"]), "counts": per[s]["counts"],
                             "changed_pixels_per_class": {"t1": per[s]["cls"][0, 1:].tolist(),
                                                          "t2": per[s]["cls"][1, 1:].tolist()},
                             "patches_with_class": {"t1": per[s]["cls_patches"][0, 1:].tolist(),
                                                    "t2": per[s]["cls_patches"][1, 1:].tolist()},
                             "patches_without_labels": sum(r["labeled_share"] == 0 for r in per[s]["rows"])}
                         for s in SPLITS}}
    (out / "prepare_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nsaved {out / 'patches.csv'} and {out / 'prepare_report.json'}")


if __name__ == "__main__":
    main()
