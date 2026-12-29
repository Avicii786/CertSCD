"""JL1 support: spec and class order, prompt file, loader (index labels 0..5, the release's val/ excluded),
validation carving and statistics, the stand-in guard, and certification + training end to end with both
directions of the certificate (5 classes: 8-bit class sets)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from certscd.constants import DATASETS, JL1, get_dataset_spec
from certscd.data.datasets import build_dataset, has_official_val
from certscd.data.splits import read_ids
from synthetic import make_dataset

REPO = Path(__file__).resolve().parents[1]

CPU = ["--trainer.accelerator", "cpu", "--trainer.precision", "32", "--trainer.benchmark", "false",
       "--trainer.log_every_n_steps", "1", "--data.num_workers", "0", "--data.labeled_batch_size", "2",
       "--data.unlabeled_batch_size", "2", "--data.eval_batch_size", "2", "--model.backbone_weights", "null",
       "--model.warmup_steps", "2"]


def run(args, cwd=REPO):
    proc = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"command failed: {' '.join(map(str, args))}\nSTDOUT\n{proc.stdout[-3000:]}\n"
                             f"STDERR\n{proc.stderr[-4000:]}")
    return proc.stdout


@pytest.fixture(scope="module")
def jl1(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("jl1") / "JL1", "jl1", n_train=40, n_test=6, size=32)


# ---------------------------------------------------------------- spec, registry, prompts

def test_spec_and_class_order():
    s = get_dataset_spec("JL1")
    assert s is JL1 and s.name in DATASETS
    assert s.num_classes == 6 and s.num_lulc == 5
    assert s.lulc_classes == ("cropland", "road", "forest-grassland", "building", "other")
    assert not has_official_val("jl1")


def test_prompt_file_matches_classes():
    lines = [ln for ln in (REPO / "configs/vlm/jl1_names.txt").read_text().splitlines() if ln.strip()]
    assert len(lines) == JL1.num_lulc
    assert [ln.split(",")[0] for ln in lines] == ["cropland", "road", "forest", "building", "bare ground"]
    queries = [q for ln in lines for q in ln.split(",")]
    assert all(q == q.strip() and q for q in queries) and len(queries) == len(set(queries))
    # no blank lines: vlm_cache.read_names counts lines for the class index
    assert all(ln.strip() for ln in (REPO / "configs/vlm/jl1_names.txt").read_text().rstrip("\n").split("\n"))


def test_base_config_budget():
    txt = (REPO / "configs/base/jl1.yaml").read_text()
    assert "dataset: jl1" in txt and "max_steps: 22750" in txt
    assert (4050 - round(0.1 * 4050)) // 8 * 50 == 22750          # 50 passes over the 3,645-pair pool


# ---------------------------------------------------------------- loader

def test_loader_reads_index_labels(jl1):
    ds = build_dataset("jl1", jl1, split="train", normalization="imagenet")
    assert len(ds.ids) == 40 and ds.ids[0].startswith("train_image_")
    for sid in ds.ids[:10]:
        l1, l2 = ds.load_labels(sid)
        assert l1.dtype == np.int64 and set(np.unique(l1)) <= set(range(6)) and set(np.unique(l2)) <= set(range(6))
        ch = l1 > 0
        assert np.array_equal(ch, l2 > 0)
        assert ((l1[ch] == 1) ^ (l2[ch] == 1)).all()               # cropland at exactly one date
    assert build_dataset("jl1", jl1, split="test", images_only=True).ids == sorted(
        p.stem for p in (jl1 / "test" / "im1").iterdir())


def test_release_val_folder_is_refused(jl1):
    assert any((jl1 / "val" / "im1").glob("*.tif"))                # the release's val/: test/ as .tif
    with pytest.raises(ValueError):
        build_dataset("jl1", jl1, split="val")


def test_stand_in_statistics_block_training(jl1):
    from dataclasses import replace
    ds = build_dataset("jl1", jl1, split="train")
    ds.spec = replace(ds.spec, stats_measured=False)
    with pytest.raises(RuntimeError, match="stats_measured=False"):
        ds[0]


def test_write_stats_finds_the_jl1_block(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    from dataset_stats import STAND_IN_NOTE, write_stats
    src = ("X = 1\n\nJL1 = DatasetSpec(\n    name=\"jl1\",\n" + STAND_IN_NOTE +
           "    mean_t1=(123.675, 116.28, 103.53),\n    std_t1=(58.395, 57.12, 57.375),\n"
           "    mean_t2=(123.675, 116.28, 103.53),\n    std_t2=(58.395, 57.12, 57.375),\n"
           "    stats_measured=False,\n)\n")
    f = tmp_path / "constants.py"
    f.write_text(src)
    vals = {"mean_t1": (100.0, 101.0, 102.0), "std_t1": (40.0, 41.0, 42.0),
            "mean_t2": (110.0, 111.0, 112.0), "std_t2": (50.0, 51.0, 52.0)}
    assert write_stats(f, "jl1", vals, "measured.")
    assert "stats_measured=True," in f.read_text() and "mean_t2=(110.00, 111.00, 112.00)," in f.read_text()
    real = (REPO / "certscd/constants.py").read_text()
    assert "JL1 = DatasetSpec(" in real                            # the block --write edits in the repo


# ---------------------------------------------------------------- splits and statistics

def test_make_splits_carves_validation(jl1, tmp_path):
    out = run(["scripts/make_splits.py", "--dataset", "jl1", "--root", str(jl1),
               "--out-dir", str(tmp_path / "splits"), "--draws", "0", "--cover-classes", "--cover-min-pairs", "20",
               "--workers", "1"])
    val = read_ids(tmp_path / "splits/jl1/val.txt")
    assert len(val) == 4 and "val  : 4 pairs" in out
    lab = read_ids(tmp_path / "splits/jl1/draw0/labeled_1_16.txt")
    unl = read_ids(tmp_path / "splits/jl1/draw0/unlabeled_1_16.txt")
    assert set(val).isdisjoint(lab + unl) and len(lab) + len(unl) == 36
    test_ids = {p.stem for p in (jl1 / "test" / "im1").iterdir()}
    assert test_ids.isdisjoint(val + lab + unl)
    out = run(["scripts/dataset_stats.py", "--dataset", "jl1", "--root", str(jl1),
               "--split-dir", str(tmp_path / "splits")])
    assert "mean_t1=(" in out and "values in the spec now" in out and "stand-ins" not in out


# ---------------------------------------------------------------- end to end (both directions)

def _fill_cache(cache, data, n_cls, size, seed, conc=0.3):
    from certscd.conformal.io import cache_path, save_probs
    rng = np.random.default_rng(seed)
    for sid in [p.stem for p in (data / "train" / "im1").iterdir()]:
        for d in (1, 2):
            if not cache_path(cache, sid, d).is_file():
                save_probs(cache_path(cache, sid, d),
                           rng.dirichlet(np.full(n_cls, conc), size=(size, size)).transpose(2, 0, 1))


def test_jl1_certify_and_train_both_directions(tmp_path):
    w = tmp_path
    data = make_dataset(w / "JL1", "jl1", n_train=40, n_test=4, size=64)
    for d in ("configs", "scripts", "certscd"):
        (w / d).symlink_to(REPO / d)
    run(["scripts/make_splits.py", "--dataset", "jl1", "--root", str(data), "--draws", "0"], w)
    cache = w / "vlm_cache" / "teacher"
    _fill_cache(cache, data, 5, 64, 0)
    base = ["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/jl1.yaml",
            "--config", "configs/main_configs/semi_softmax.yaml"]
    common = ["--data.root", str(data), "--data.label_fraction", "0.5", "--data.draw", "0",
              "--trainer.max_steps", "4", "--trainer.val_check_interval", "2", "--model.ssl_warmup_steps", "1",
              "--model.tau", "0.5", "--data.monitor_size", "4", "--data.normalization", "imagenet", *CPU]
    # A: certified changes added (the SECOND method)
    out = run(["scripts/certify_pairs.py", "--root", str(data), "--dataset", "jl1", "--cache", str(cache),
               "--fraction", "0.5", "--draw", "0", "--alpha", "0.5", "--alpha-cov", "0.5", "--min-class-pairs", "20"], w)
    assert "certified as changed" in out
    maps = w / "vlm_cache" / "certified" / "jl1_conformal_a0.5_mp20_1_2_draw0"
    arrs = [np.load(f) for f in maps.glob("*.npy")]
    assert arrs and all(a.dtype == np.uint8 for a in arrs)          # 5 classes: 8-bit class sets
    out = run(base + ["--config", "configs/main_configs/semi_vlm.yaml", "--data.vlm_maps", str(maps), *common], w)
    assert "VLM: changes added" in out
    assert (w / f"experiments/semi_sup_experiments/jl1_semi_softmax_perhead_vlm-{maps.name}_tau0.5_1_2_draw0").is_dir()
    # B: the no-change direction only (with the test's tau)
    run(["scripts/certify_pairs.py", "--root", str(data), "--dataset", "jl1", "--cache", str(cache),
         "--fraction", "0.5", "--draw", "0", "--alpha", "0.5", "--alpha-cov", "0.5", "--alpha-nc", "0.5",
         "--min-class-pairs", "20"], w)
    maps_b = w / "vlm_cache" / "certified" / "jl1_conformal_a0.5_mp20_nc0.5_1_2_draw0"
    out = run(base + ["--config", "configs/main_configs/semi_vlm_checks.yaml",
                      "--config", "configs/ablation_configs/vlm_no_add.yaml",
                      "--config", "configs/ablation_configs/vlm_no_veto.yaml",
                      "--data.vlm_maps", str(maps_b), *common], w)
    assert "teacher 'changed' vetoed" in out
    run_b = w / f"experiments/semi_sup_experiments/jl1_semi_softmax_perhead_vlm-{maps_b.name}_noadd_noveto_cc_nv_tau0.5_1_2_draw0"
    cks = sorted(run_b.rglob("best-*.ckpt"))
    assert cks
    run(["scripts/evaluate.py", "--ckpt", str(cks[-1]), "--root", str(data), "--num-workers", "0",
         "--batch-size", "2", "--model", "teacher"], w)
    res = json.loads((cks[-1].parent.parent / "eval_test_teacher.json").read_text())
    assert res["split"] == "test" and res["pairs"] == 4
