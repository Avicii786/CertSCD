"""scripts/prepare_hiucd_mini.py on a small stand-in of the Hi-UCD mini release (numpy and PIL only)."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "prepare_hiucd_mini.py"
DATES = {"train": ("2017", "2018"), "val": ("2017", "2018"), "test": ("2018", "2019")}


def release(root: Path, size=(16, 16), names=("583536_18", "585541_51"), seed=0) -> dict:
    """Release layout: <split>/image/<y>/9/<name>.png and <split>/mask_merge/<y1>_<y2>/9/<name>.png."""
    rng = np.random.default_rng(seed)
    masks = {}
    for split, (y1, y2) in DATES.items():
        for d in (f"image/{y1}/9", f"image/{y2}/9", f"mask_merge/{y1}_{y2}/9"):
            (root / split / d).mkdir(parents=True, exist_ok=True)
        for n in names:
            for y in (y1, y2):
                Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)).save(root / split / f"image/{y}/9/{n}.png")
            ch = rng.integers(0, 3, size).astype(np.uint8)
            c1 = rng.integers(0, 10, size).astype(np.uint8)
            c2 = np.where(ch == 1, c1, rng.integers(0, 10, size)).astype(np.uint8)
            m = np.stack([c1, c2, ch], -1)
            Image.fromarray(m).save(root / split / f"mask_merge/{y1}_{y2}/9/{n}.png")
            masks[(split, n)] = m
    return masks


def run(src: Path, out: Path, patch=8):
    return subprocess.run([sys.executable, str(SCRIPT), "--src", str(src), "--out", str(out),
                           "--patch", str(patch), "--workers", "1"], capture_output=True, text=True)


def load(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.array(im)


def test_cut_and_label_rules(tmp_path):
    src, out = tmp_path / "rel", tmp_path / "cut"
    masks = release(src)
    r = run(src, out)
    assert r.returncode == 0, r.stdout + r.stderr
    for split in DATES:
        for k in ("im1", "im2", "label1", "label2", "label", "mask"):
            assert len(list((out / split / k).glob("*.png"))) == 2 * 4, (split, k)
    # patches put back together give the release's image and mask exactly
    for (split, n), m in masks.items():
        y1 = DATES[split][0]
        full = load(src / split / f"image/{y1}/9/{n}.png")
        rows = [np.concatenate([load(out / split / "im1" / f"{n}_{i}_{j}.png") for j in (0, 1)], 1) for i in (0, 1)]
        assert np.array_equal(np.concatenate(rows, 0), full)
        mrows = [np.concatenate([load(out / split / "mask" / f"{n}_{i}_{j}.png") for j in (0, 1)], 1) for i in (0, 1)]
        assert np.array_equal(np.concatenate(mrows, 0), m)
        # label rules on the whole image
        c1, c2, ch = m[..., 0], m[..., 1], m[..., 2]
        chg = np.concatenate([np.concatenate([load(out / split / "label" / f"{n}_{i}_{j}.png") for j in (0, 1)], 1)
                              for i in (0, 1)], 0)
        assert chg.dtype == np.uint8 and chg.ndim == 2
        assert ((chg == 255) == (ch == 0)).all() and ((chg == 0) == (ch == 1)).all() and ((chg == 1) == (ch == 2)).all()
        for key, c in (("label1", c1), ("label2", c2)):
            lab = np.concatenate([np.concatenate([load(out / split / key / f"{n}_{i}_{j}.png") for j in (0, 1)], 1)
                                  for i in (0, 1)], 0)
            assert (lab[ch == 1] == 0).all()
            assert (lab[ch == 0] == 255).all()
            known = (ch == 2) & (c >= 1)
            assert (lab[known] == c[known]).all()
            assert (lab[(ch == 2) & (c == 0)] == 255).all()
    rows = list(csv.DictReader(open(out / "patches.csv")))
    assert len(rows) == 3 * 2 * 4 and {r["split"] for r in rows} == set(DATES)
    rep = json.loads((out / "prepare_report.json").read_text())
    assert rep["splits"]["test"]["dates"] == ["2018", "2019"] and rep["splits"]["train"]["patches"] == 8
    c = rep["splits"]["train"]["counts"]
    assert c["unlabeled"] + c["no_change"] + c["change"] == c["px"] == 2 * 16 * 16
    assert c["no_change_classes_differ"] == 0


def test_refuses_existing_output(tmp_path):
    src, out = tmp_path / "rel", tmp_path / "cut"
    release(src)
    out.mkdir()
    (out / "x.txt").write_text("keep")
    r = run(src, out)
    assert r.returncode != 0 and "already has files" in r.stdout + r.stderr
    assert (out / "x.txt").read_text() == "keep"


def test_stops_on_bad_size_and_missing_file(tmp_path):
    src = tmp_path / "rel"
    release(src, size=(12, 16))
    r = run(src, tmp_path / "cut1")
    assert r.returncode != 0 and "not a multiple" in r.stdout + r.stderr

    src2 = tmp_path / "rel2"
    release(src2)
    (src2 / "val" / "image" / "2018" / "9" / "585541_51.png").unlink()
    r = run(src2, tmp_path / "cut2")
    assert r.returncode != 0 and "differ" in r.stdout + r.stderr


def test_stops_on_out_of_range_values(tmp_path):
    src = tmp_path / "rel"
    release(src)
    p = src / "test" / "mask_merge" / "2018_2019" / "9" / "583536_18.png"
    m = load(p).copy()
    m[0, 0, 2] = 3
    Image.fromarray(m).save(p)
    r = run(src, tmp_path / "cut")
    assert r.returncode != 0 and "out of range" in r.stdout + r.stderr


@pytest.mark.parametrize("inside", [False, True])
def test_refuses_output_in_release(tmp_path, inside):
    src = tmp_path / "rel"
    release(src)
    r = run(src, src / "cut" if inside else src)
    assert r.returncode != 0 and "must not be the release folder" in r.stdout + r.stderr
