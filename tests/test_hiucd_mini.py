"""Hi-UCD mini: spec, loader with unlabeled pixels (255), audit, splits with the coverage threshold,
statistics, and calibration that leaves unlabeled pixels out. Numpy / PIL only (no training here;
the end-to-end training test is tests/test_pipeline.py::test_hiucd_mini_certify_and_train)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from synthetic import make_dataset

from certscd.constants import HIUCD_MINI, IGNORE_INDEX, get_dataset_spec
from certscd.data.datasets import build_dataset, has_official_val
from certscd.data.label_stats import pair_histogram

REPO = Path(__file__).resolve().parents[1]


def run(args, cwd):
    proc = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"command failed: {' '.join(map(str, args))}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return proc.stdout


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    w = tmp_path_factory.mktemp("hiucd")
    return make_dataset(w / "HiUCD_mini_512", "hiucd_mini", n_train=24, n_val=4, n_test=4, size=32)


def test_spec():
    s = get_dataset_spec("hiucd_mini")
    assert s is HIUCD_MINI and s.num_lulc == 9 and s.classes[0] == "unchanged"
    assert s.classes[1:] == ("water", "grass", "building", "green house", "road", "bridge", "others",
                             "bare land", "woodland")
    assert has_official_val("hiucd_mini") and not has_official_val("jl1")
    names = (REPO / "configs/vlm/hiucd_mini_names.txt").read_text().splitlines()
    assert len([n for n in names if n.strip()]) == s.num_lulc


def test_loader_reads_unlabeled_as_ignore(data):
    for split, n in (("train", 96), ("val", 16), ("test", 16)):
        ds = build_dataset("hiucd_mini", data, split=split, normalization="imagenet")
        assert len(ds.ids) == n, split
    ds = build_dataset("hiucd_mini", data, split="train", normalization="imagenet")
    seen_ign = seen_chg = 0
    for sid in ds.ids:
        l1, l2 = ds.load_labels(sid)
        ch = ds.derive_change(l1, l2)
        assert set(np.unique(ch)) <= {0, 1, IGNORE_INDEX}
        assert np.array_equal(ch, ds.load_bcd(sid))                       # the stored change map agrees
        assert np.array_equal(l1 == IGNORE_INDEX, ch == IGNORE_INDEX) and np.array_equal(l2 == IGNORE_INDEX, ch == IGNORE_INDEX)
        assert ((l1[ch == 0] == 0).all() and (l1[ch == 1] >= 1).all() and (l1[ch == 1] <= 9).all())
        seen_ign += int((ch == IGNORE_INDEX).sum())
        seen_chg += int((ch == 1).sum())
    assert seen_ign > 0 and seen_chg > 0


def test_derive_change_rejects_one_date_unlabeled(data):
    ds = build_dataset("hiucd_mini", data, split="val", normalization="imagenet")
    l1 = np.zeros((4, 4), np.int64)
    l2 = l1.copy()
    l1[0, 0] = IGNORE_INDEX
    with pytest.raises(ValueError, match="one date only"):
        ds.derive_change(l1, l2)
    l2[0, 0] = IGNORE_INDEX
    l1[1, 1], l2[1, 1] = 3, 5
    assert ds.derive_change(l1, l2).tolist()[0][0] == IGNORE_INDEX and ds.derive_change(l1, l2)[1, 1] == 1


def test_index_label_range(tmp_path, data):
    ds = build_dataset("hiucd_mini", data, split="val", normalization="imagenet")
    with pytest.raises(ValueError, match="outside"):
        ds.index_label(np.array([[0, 10]], np.uint8), "x")                # 10 is not a class
    assert ds.index_label(np.array([[0, 255, 9]], np.uint8), "x").tolist() == [[0, 255, 9]]
    jl = make_dataset(tmp_path / "JL1", "jl1", n_train=4, n_test=2, size=16)
    lds = build_dataset("jl1", jl, split="train", normalization="imagenet")
    with pytest.raises(ValueError, match="outside"):
        lds.index_label(np.array([[0, 255]], np.uint8), "x")              # no unlabeled pixels on JL1


def test_pair_histogram_skips_unlabeled():
    l1 = np.array([[0, 3, 255], [2, 0, 255]])
    l2 = np.array([[0, 5, 255], [4, 0, 255]])
    h = pair_histogram(l1, l2, 10)
    assert h.sum() == 4 and h[0, 0] == 2 and h[3, 5] == 1 and h[2, 4] == 1


def test_audit_coverage_splits_and_stats(tmp_path, data):
    w = tmp_path
    for d in ("configs", "scripts", "certscd"):
        (w / d).symlink_to(REPO / d)
    out = run(["scripts/audit_labels.py", "--dataset", "hiucd_mini", "--root", str(data), "--split", "train",
               "--workers", "1"], w)
    rep = json.loads((w / "experiments/analysis/audit_hiucd_mini_train.json").read_text())
    assert rep["files_with_errors"] == 0 and rep["bcd_disagreement_pixels"] == 0
    assert rep["footprint_disagreement_pixels"] == 0 and 0 < rep["unlabeled_share"] < 1
    assert "unlabeled pixels" in out

    # splits: the whole train split is the pool (own val folder); coverage rule with a threshold
    out = run(["scripts/make_splits.py", "--dataset", "hiucd_mini", "--root", str(data), "--draws", "0",
               "--cover-classes", "--cover-min-pairs", "8", "--workers", "1"], w)
    assert "own val split" in out and "pool : 96 pairs" in out
    assert not (w / "splits/hiucd_mini/val.txt").exists()
    lab = (w / "splits/hiucd_mini/draw0/labeled_1_16.txt").read_text().split()
    assert len(lab) == 6                                                 # round(96 / 16)
    seed = json.loads((w / "splits/hiucd_mini/draw0/draw_seed.json").read_text())
    assert seed["cover_min_pairs"] == 8
    # the required slots are exactly the class-dates found in >= 8 pool pairs
    ds = build_dataset("hiucd_mini", data, split="train")
    cnt = {}
    for sid in ds.ids:
        l1, l2 = ds.load_labels(sid)
        ch = ds.derive_change(l1, l2) == 1
        for t, l in (("t1", l1), ("t2", l2)):
            for c in np.unique(l[ch]):
                cnt[(t, int(c))] = cnt.get((t, int(c)), 0) + 1
    want = sorted(f"{t}:{HIUCD_MINI.classes[c]}" for (t, c), k in cnt.items() if k >= 8)
    assert sorted(seed["required"]) == want and want
    run(["scripts/split_coverage.py", "--dataset", "hiucd_mini", "--root", str(data), "--draws", "0",
         "--workers", "1"], w)


def test_calibration_leaves_unlabeled_pixels_out():
    """Pixels marked 255 in the change map count neither as unchanged (false certification) nor as
    changed: calibrating with an unlabeled region gives the same offsets as cutting that region out."""
    from certscd.conformal.calibrate import calibrate
    from certscd.conformal.evaluate import pair_stats

    rng = np.random.default_rng(0)
    n_cls, h, w, pairs = 3, 8, 12, 30

    def probs(top):
        p = np.full((n_cls, h, w), 0.05, np.float32)
        np.put_along_axis(p, top[None], 0.9, axis=0)
        return p / p.sum(0, keepdims=True)

    full, cut = {}, {}
    for k in range(pairs):
        t1 = rng.integers(0, n_cls, (h, w))
        t2 = t1.copy()
        change = np.zeros((h, w), np.int64)
        change[:3, :4] = 1
        t2[:3, :4] = (t1[:3, :4] + 1) % n_cls
        if k % 2:                                  # some confident false changes on unchanged pixels
            t2[5, 6:8] = (t1[5, 6:8] + 1) % n_cls
        # unlabeled block on the right: the teacher sees a change everywhere there
        t2[:, 8:] = (t1[:, 8:] + 1) % n_cls
        change[:, 8:] = IGNORE_INDEX
        y1 = np.where(change == 1, t1, -1)
        y2 = np.where(change == 1, t2, -1)
        full[str(k)] = (probs(t1), probs(t2), y1, y2, change)
        cut[str(k)] = (probs(t1)[:, :, :8], probs(t2)[:, :, :8], y1[:, :8], y2[:, :8], change[:, :8] == 1)
    ids = sorted(full)
    a = calibrate(lambda s: full[s], ids, ["a", "b", "c"], alpha_cov=0.2, alphas=[0.1, 0.2], seed=0)
    b = calibrate(lambda s: cut[s], ids, ["a", "b", "c"], alpha_cov=0.2, alphas=[0.1, 0.2], seed=0)
    assert a.lam_hats == b.lam_hats and np.allclose(a.thresholds, b.thresholds)
    sa = pair_stats(*full["1"], a.thresholds, a.lam_hats)
    sb = pair_stats(*cut["1"], b.thresholds, b.lam_hats)
    for key in ("pixels", "changed", "unchanged", "setsize_all"):
        assert sa[key] == sb[key], key
    assert np.array_equal(sa["op"], sb["op"])                 # certified counts: labelled pixels only
    assert sa["pixels"] == h * 8


def test_prepare_report_matches_loader(data):
    rep = json.loads((data / "prepare_report.json").read_text())
    assert rep["splits"]["train"]["patches"] == 96 and rep["splits"]["test"]["dates"] == ["2018", "2019"]
    ds = build_dataset("hiucd_mini", data, split="train")
    ign = sum(int((ds.derive_change(*ds.load_labels(s)) == IGNORE_INDEX).sum()) for s in ds.ids)
    assert ign == rep["splits"]["train"]["counts"]["unlabeled"]
    assert Image.open(data / "train" / "label1" / f"{ds.ids[0]}.png").mode == "L"


def test_feasibility_on_the_own_val_folder(tmp_path, data):
    """--eval-set val on a dataset with its own val/ folder: the val pairs, read from --eval-cache."""
    from certscd.conformal.io import cache_path, save_probs
    w = tmp_path
    for d in ("configs", "scripts", "certscd"):
        (w / d).symlink_to(REPO / d)
    run(["scripts/make_splits.py", "--dataset", "hiucd_mini", "--root", str(data), "--draws", "0", "--workers", "1"], w)
    rng = np.random.default_rng(0)
    for split, cache in (("train", w / "c"), ("val", w / "c_val")):
        for sid in build_dataset("hiucd_mini", data, split=split, images_only=True).ids:
            for d in (1, 2):
                save_probs(cache_path(cache, sid, d), rng.dirichlet(np.full(9, 0.3), size=(32, 32)).transpose(2, 0, 1))
    args = ["scripts/feasibility_cp.py", "--dataset", "hiucd_mini", "--root", str(data), "--cache", str(w / "c"),
            "--eval-set", "val", "--max-eval", "0", "--fraction", "0.5", "--alpha-cov", "0.3", "--alphas", "0.1",
            "--alphas-nc", "--no-plot", "--out", "v.json"]
    run(args + ["--eval-cache", str(w / "c_val")], w)
    rep = json.loads((w / "v.json").read_text())
    assert rep["eval_set"] == "val" and rep["evaluation_pairs"] == 16 and rep["eval_cache"].endswith("c_val")
    proc = subprocess.run([sys.executable, *args], cwd=w, capture_output=True, text=True)
    assert proc.returncode != 0 and "missing from the cache" in proc.stdout + proc.stderr   # val pairs not in --cache


def test_results_pool_the_draws_of_a_vlm_run(tmp_path):
    """A VLM run's name holds its maps' draw; the draws of one method must still share one row."""
    maps = "vlm-hiucd_mini_conformal_a0.1_mp20_nc0.1_1_16_draw{d}_noadd_noveto_cc_nv_um"
    runs = {f"hiucd_mini_semi_softmax_perhead_{maps.format(d=d)}_1_16_draw{d}": s for d, s in ((0, 0.0671), (1, 0.0401))}
    runs["hiucd_mini_semi_softmax_perhead_um_1_16_draw0"] = 0.0859
    runs["hiucd_mini_semi_softmax_perhead_um_1_16_draw1"] = 0.0229
    runs["hiucd_mini_semi_softmax_perhead_vlm-hiucd_mini_conformal_a0.1_1_8_draw0_um_1_16_draw0"] = 0.05   # other maps
    for name, sek in runs.items():
        v = tmp_path / "experiments" / "semi_sup_experiments" / name / "version_0"
        v.mkdir(parents=True)
        (v / "eval_test_teacher.json").write_text(json.dumps(
            {"dataset": "hiucd_mini", "model": "teacher", "sek": sek, "miou": 0.6, "fscd": 0.3, "oa": 0.9}))
    out = run([str(REPO / "scripts/collect_results.py"), "--exp-dir", str(tmp_path / "experiments")], tmp_path)
    assert ("| hiucd_mini | semi_softmax_perhead_vlm-hiucd_mini_conformal_a0.1_mp20_nc0.1_noadd_noveto_cc_nv_um "
            "| 1_16 | teacher | 2 | 5.36 ± 1.91 |") in out
    assert "| hiucd_mini | semi_softmax_perhead_um | 1_16 | teacher | 2 | 5.44 ± 4.45 |" in out
    assert "| semi_softmax_perhead_vlm-hiucd_mini_conformal_a0.1_1_8_draw0_um | 1_16 | teacher | 1 |" in out
