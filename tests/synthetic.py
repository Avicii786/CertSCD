"""Tiny synthetic SECOND / JL1 / Hi-UCD mini folders with the real on-disk layout (for tests).

Labels are RGB-coloured with the real colormaps: white (unchanged) background
and a few changed rectangles whose t1 and t2 classes always differ. Hi-UCD mini: a stand-in of the
release (3-channel masks with unlabeled bands), cut by scripts/prepare_hiucd_mini.py as for the real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from certscd.constants import get_dataset_spec


def _write_split(root: Path, split: str, ids: list[str], spec, size: int, rng) -> None:
    d = root / split
    for sub in ("A", "B", "labelA_rgb", "labelB_rgb", "label_bcd"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    cmap = np.array(spec.colormap, dtype=np.uint8)
    n = spec.num_lulc
    for sid in ids:
        lab1 = np.zeros((size, size), np.int64)
        lab2 = np.zeros((size, size), np.int64)
        for _ in range(rng.integers(1, 4)):
            h, w = rng.integers(size // 8, size // 2, size=2)
            y, x = rng.integers(0, size - h), rng.integers(0, size - w)
            i = rng.integers(1, n + 1)
            j = rng.choice([c for c in range(1, n + 1) if c != i])
            lab1[y:y + h, x:x + w] = i
            lab2[y:y + h, x:x + w] = j
        img1 = (rng.random((size, size, 3)) * 255).astype(np.uint8)
        img2 = img1.copy()
        changed = lab1 > 0
        img2[changed] = (cmap[lab2[changed]] * 0.7 + 30).astype(np.uint8)
        img1[changed] = (cmap[lab1[changed]] * 0.7 + 30).astype(np.uint8)
        Image.fromarray(img1).save(d / "A" / f"{sid}.png")
        Image.fromarray(img2).save(d / "B" / f"{sid}.png")
        Image.fromarray(cmap[lab1]).save(d / "labelA_rgb" / f"{sid}.png")
        Image.fromarray(cmap[lab2]).save(d / "labelB_rgb" / f"{sid}.png")
        Image.fromarray((changed * 255).astype(np.uint8)).save(d / "label_bcd" / f"{sid}.png")


def _write_index_split(root: Path, split: str, ids: list[str], spec, size: int, rng, *,
                       cropland: bool = False) -> None:
    """Index-map layout (JL1): im1, im2, label1, label2 (index maps, mode L), label (binary 0/1, mode L).
    cropland=True (JL1): every change has class 1 at one date and another class at the other."""
    d = root / split
    for sub in ("im1", "im2", "label1", "label2", "label"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    cmap = np.array(spec.colormap, dtype=np.uint8)
    n = spec.num_lulc
    for sid in ids:
        lab1 = np.zeros((size, size), np.uint8)
        lab2 = np.zeros((size, size), np.uint8)
        for _ in range(rng.integers(1, 4)):
            h, w = rng.integers(size // 8, size // 2, size=2)
            y, x = rng.integers(0, size - h), rng.integers(0, size - w)
            i = rng.integers(1, n + 1)
            j = rng.choice([c for c in range(1, n + 1) if c != i])
            if cropland:
                i, j = 1, int(rng.integers(2, n + 1))
                if rng.random() < 0.5:
                    i, j = j, i
            lab1[y:y + h, x:x + w] = i
            lab2[y:y + h, x:x + w] = j
        img1 = (rng.random((size, size, 3)) * 255).astype(np.uint8)
        img2 = img1.copy()
        changed = lab1 > 0
        img1[changed] = (cmap[lab1[changed]] * 0.7 + 30).astype(np.uint8)
        img2[changed] = (cmap[lab2[changed]] * 0.7 + 30).astype(np.uint8)
        Image.fromarray(img1).save(d / "im1" / f"{sid}.png")
        Image.fromarray(img2).save(d / "im2" / f"{sid}.png")
        Image.fromarray(lab1).save(d / "label1" / f"{sid}.png")
        Image.fromarray(lab2).save(d / "label2" / f"{sid}.png")
        Image.fromarray(changed.astype(np.uint8)).save(d / "label" / f"{sid}.png")


HIUCD_DATES = {"train": ("2017", "2018"), "val": ("2017", "2018"), "test": ("2018", "2019")}


def make_hiucd_release(root: str | Path, ids: dict, size: int, rng, spec) -> Path:
    """Hi-UCD mini release layout: <split>/image/<y>/9/<id>.png and <split>/mask_merge/<y1>_<y2>/9/<id>.png
    (channels: t1 class, t2 class, change 0 unlabeled / 1 no change / 2 change). Each image: a land-cover
    background kept at both dates, changed rectangles (classes differ), and an unlabeled band (change 0)."""
    root = Path(root)
    cmap = np.array(spec.colormap, dtype=np.uint8)
    n = spec.num_lulc
    for split, (y1, y2) in HIUCD_DATES.items():
        for d in (f"image/{y1}/9", f"image/{y2}/9", f"mask_merge/{y1}_{y2}/9"):
            (root / split / d).mkdir(parents=True, exist_ok=True)
        for sid in ids[split]:
            c1 = np.full((size, size), rng.integers(1, n + 1), np.uint8)
            c2 = c1.copy()
            ch = np.ones((size, size), np.uint8)
            for _ in range(rng.integers(1, 4)):
                h, w = rng.integers(size // 8, size // 2, size=2)
                y, x = rng.integers(0, size - h), rng.integers(0, size - w)
                i = rng.integers(1, n + 1)
                j = rng.choice([c for c in range(1, n + 1) if c != i])
                c1[y:y + h, x:x + w], c2[y:y + h, x:x + w], ch[y:y + h, x:x + w] = i, j, 2
            band = rng.integers(0, size // 2)
            ch[:, band:band + size // 8] = 0                        # unlabeled band
            c1[:, band:band + size // 16] = 0                       # partly without a class too, as in the release
            c2[:, band:band + size // 16] = 0
            img1 = (rng.random((size, size, 3)) * 255).astype(np.uint8)
            img2 = img1.copy()
            img1 = np.where((c1 > 0)[..., None], (cmap[c1] * 0.7 + 30).astype(np.uint8), img1)
            img2 = np.where((c2 > 0)[..., None], (cmap[c2] * 0.7 + 30).astype(np.uint8), img2)
            Image.fromarray(img1).save(root / split / f"image/{y1}/9/{sid}.png")
            Image.fromarray(img2).save(root / split / f"image/{y2}/9/{sid}.png")
            Image.fromarray(np.stack([c1, c2, ch], -1)).save(root / split / f"mask_merge/{y1}_{y2}/9/{sid}.png")
    return root


def make_dataset(root: str | Path, dataset: str = "second", *, n_train: int = 48, n_val: int = 8,
                 n_test: int = 8, size: int = 64, seed: int = 0) -> Path:
    spec = get_dataset_spec(dataset)
    root = Path(root)
    rng = np.random.default_rng(seed)
    if spec.name == "hiucd_mini":      # a release of (2 size) x (2 size) images, cut into size x size patches
        import subprocess
        import sys
        ids = {"train": [f"5835{k:02d}_{k % 7}" for k in range(n_train)],
               "val": [f"5836{k:02d}_{k % 7}" for k in range(n_val)],
               "test": [f"5837{k:02d}_{k % 7}" for k in range(n_test)]}
        rel = make_hiucd_release(root.parent / f"{root.name}_release", ids, 2 * size, rng, spec)
        script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_hiucd_mini.py"
        proc = subprocess.run([sys.executable, str(script), "--src", str(rel), "--out", str(root),
                               "--patch", str(size), "--workers", "1"], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stdout + proc.stderr)
        return root
    if spec.name == "jl1":             # val/ is test/ again with .tif images and *_gray labels (never read)
        train = [f"train_image_{k}" for k in range(n_train)]
        test = [f"test_image_{k}" for k in range(n_test)]
        _write_index_split(root, "train", train, spec, size, rng, cropland=True)
        _write_index_split(root, "test", test, spec, size, np.random.default_rng(seed + 1), cropland=True)
        v = root / "val"
        for a, b in (("im1", "im1"), ("im2", "im2"), ("label1", "label1_gray"), ("label2", "label2_gray")):
            (v / b).mkdir(parents=True, exist_ok=True)
            for sid in test:
                im = Image.open(root / "test" / a / f"{sid}.png")
                im.save(v / b / (f"{sid}.tif" if a.startswith("im") else f"{sid}.png"))
        (root / "list").mkdir(exist_ok=True)
        for split, ids in (("train", train), ("test", test)):
            (root / "list" / f"{split}_list.txt").write_text("\n".join(f"{i}.png" for i in ids) + "\n")
        return root
    train = [f"{k:05d}" for k in range(n_train)]
    test = [f"{k:05d}" for k in range(1000, 1000 + n_test)]
    _write_split(root, "train", train, spec, size, rng)
    _write_split(root, "test", test, spec, size, rng)
    if spec.name == "second":
        (root / "train.txt").write_text("\n".join(f"{i}.png" for i in train) + "\n")
        (root / "test.txt").write_text("\n".join(f"{i}.png" for i in test) + "\n")
    else:                              # a SECOND-style dataset with its own val/ folder
        val = [f"{k:05d}" for k in range(2000, 2000 + n_val)]
        _write_split(root, "val", val, spec, size, rng)
    return root
