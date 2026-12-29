"""End-to-end on synthetic data: splits -> audit -> coverage -> train (CLI) -> test / evaluate.

Slow-ish (a few minutes on CPU). Run with:  pytest -q tests/test_pipeline.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from synthetic import make_dataset

REPO = Path(__file__).resolve().parents[1]

CPU = ["--trainer.accelerator", "cpu", "--trainer.precision", "32", "--trainer.benchmark", "false",
       "--trainer.log_every_n_steps", "1", "--data.num_workers", "0", "--data.labeled_batch_size", "2",
       "--data.unlabeled_batch_size", "2", "--data.eval_batch_size", "2", "--model.backbone_weights", "null",
       "--model.warmup_steps", "2"]


def run(args, cwd):
    proc = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"command failed: {' '.join(args)}\nSTDOUT\n{proc.stdout[-4000:]}\nSTDERR\n{proc.stderr[-6000:]}")
    return proc.stdout


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    data = make_dataset(work / "SECOND", "second")
    for d in ("configs", "scripts", "certscd"):
        (work / d).symlink_to(REPO / d)
    out = run(["scripts/make_splits.py", "--dataset", "second", "--root", str(data)], work)
    assert "verified" in out
    return work, data


def best_ckpt(run_dir: Path) -> Path:
    cks = sorted(run_dir.rglob("best-*.ckpt"))
    assert cks, f"no checkpoint under {run_dir}"
    return cks[-1]


def test_splits_are_nested_and_val_fixed(work):
    w, _ = work
    val = (w / "splits/second/val.txt").read_text().split()
    assert len(val) == 5                                   # 10% of 48
    for d in (0, 1, 2):
        a = set((w / f"splits/second/draw{d}/labeled_1_16.txt").read_text().split())
        b = set((w / f"splits/second/draw{d}/labeled_1_8.txt").read_text().split())
        assert a < b and not (a & set(val))
    # refuses to silently change the validation set
    proc = subprocess.run([sys.executable, "scripts/make_splits.py", "--dataset", "second", "--root",
                           str(work[1]), "--val-seed", "5"], cwd=w, capture_output=True, text=True)
    assert proc.returncode != 0 and "exists and differs" in (proc.stdout + proc.stderr)


def test_audit_and_coverage(work):
    w, data = work
    out = run(["scripts/audit_labels.py", "--dataset", "second", "--root", str(data), "--workers", "2"], w)
    rep = json.loads((w / "experiments/analysis/audit_second_train.json").read_text())
    assert rep["files_with_errors"] == 0 and rep["same_class_change_pixels"] == 0
    assert rep["bcd_disagreement_pixels"] == 0 and "OK" in out
    run(["scripts/split_coverage.py", "--dataset", "second", "--root", str(data), "--workers", "2"], w)
    cov = json.loads((w / "splits/second/coverage.json").read_text())
    assert "draw0/1_16" in cov["splits"] and "missing_classes" in cov["splits"]["draw0/1_16"]


def test_supervised_and_semi_training_and_test(work):
    w, data = work
    base = ["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml",
            "--config", "configs/base/second.yaml"]
    # labeled-only softmax baseline
    run(base + ["--config", "configs/main_configs/supervised_softmax.yaml", "--data.root", str(data),
                "--trainer.max_steps", "4", "--trainer.val_check_interval", "2", *CPU], w)
    sup_dir = w / "experiments/supervised_experiments/second_sup_softmax_1_8_draw0"
    assert best_ckpt(sup_dir)
    # B1 with the monitor set, plus two overlays stacked on top (set labels, no SC loss)
    out = run(base + ["--config", "configs/main_configs/semi_softmax.yaml",
                      "--config", "configs/ablation_configs/class_sets.yaml",
                      "--config", "configs/ablation_configs/no_sc.yaml",
                      "--data.root", str(data), "--trainer.max_steps", "6", "--trainer.val_check_interval", "3",
                      "--model.ssl_warmup_steps", "2", "--model.tau", "0.5", "--data.monitor_size", "4", *CPU], w)
    # console table after each validation, with the EMA-teacher row and pseudo-label line
    head = "Epoch | Train-Loss | Val-Loss |     SeK |  F1-SCD |  F1-BCD |    mIoU |   Score |      OA |        LR"
    assert out.count(head) == 2 and "\n" + "-" * len(head) + "\n" in out     # one block per validation
    assert "\n    0 |" in out and "\n    1 |" in out and "\n  EMA |" in out
    assert "Optimizer updates: 6; skipped non-finite steps: 0" in out and "pseudo-labels:" in out
    assert "(of which sets" in out
    semi_dir = w / "experiments/semi_sup_experiments/second_semi_softmax_perhead_sets_nosc_tau0.5_1_8_draw0"
    ck = best_ckpt(semi_dir)
    cfg = sorted(semi_dir.rglob("config.yaml"))[-1]
    import torch
    state = torch.load(ck, map_location="cpu", weights_only=False)
    assert bool(state["state_dict"]["teacher_ready"]), "teacher should be initialised after warm-up"
    assert [p.name for p in semi_dir.rglob("events.out.tfevents.*")]
    shown = run(["scripts/show_runs.py", str(semi_dir)], w)
    assert "SeK-T" in shown and "prec_tr" in shown and "best teacher SeK" in shown
    assert "cls_cov" in shown and "set_ok" in shown
    best = run(["scripts/show_runs.py", "--best", str(semi_dir)], w)
    assert "P_bcd" in best and "R_bcd" in best and semi_dir.name in best and "no validation" not in best
    # Lightning CLI test with the run's own saved config (student)
    run(["scripts/train.py", "test", "--config", str(cfg), "--ckpt_path", str(ck), "--trainer.logger", "false"], w)
    metrics = sorted(w.rglob("test_metrics.json"))
    assert metrics and json.loads(metrics[-1].read_text())["model"] == "student"
    # evaluate.py: explicit student / EMA teacher, test and val splits
    for extra, who, split in ((["--model", "student"], "student", "test"), ([], "teacher", "test"),
                              (["--split", "val", "--use-teacher"], "teacher", "val")):
        run(["scripts/evaluate.py", "--ckpt", str(ck), "--root", str(data), "--num-workers", "0",
             "--batch-size", "2", *extra], w)
        res = json.loads((ck.parent.parent / f"eval_{split}_{who}.json").read_text())
        assert res["model"] == who and res["split"] == split and 0.0 <= res["miou"] <= 1.0
        assert res["pairs"] == (8 if split == "test" else 5)


@pytest.mark.parametrize("overlay,name", [
    (None, "second_semi_softmax_perhead_1_16_draw1"),
    ("softmax_consistency.yaml", "second_semi_softmax_consistency_1_16_draw1"),
    ("class_sets.yaml", "second_semi_softmax_perhead_sets_1_16_draw1"),
    ("strict_frame.yaml", "second_semi_softmax_perhead_strict_1_16_draw1"),
])
def test_every_baseline_variant_trains(work, overlay, name):
    w, data = work
    args = ["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config",
            "configs/base/second.yaml", "--config", "configs/main_configs/semi_softmax.yaml"]
    if overlay:
        args += ["--config", f"configs/ablation_configs/{overlay}"]
    run(args + ["--data.root", str(data), "--data.label_fraction", "0.0625", "--data.draw", "1",
                "--trainer.max_steps", "3", "--trainer.val_check_interval", "3", "--model.ssl_warmup_steps", "1",
                *CPU], w)
    assert best_ckpt(w / "experiments/semi_sup_experiments" / name)


def test_unimatch_framework_trains(work):
    w, data = work
    out = run(["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/second.yaml",
               "--config", "configs/main_configs/semi_softmax.yaml", "--config", "configs/framework_configs/unimatch.yaml",
               "--data.root", str(data), "--data.label_fraction", "0.0625", "--data.draw", "1",
               "--trainer.max_steps", "4", "--trainer.val_check_interval", "2", "--model.ssl_warmup_steps", "1",
               *CPU], w)
    assert "\n  EMA |" in out and "pseudo-labels:" in out
    ck = best_ckpt(w / "experiments/semi_sup_experiments/second_semi_softmax_perhead_um_1_16_draw1")
    import torch
    hp = torch.load(ck, map_location="cpu", weights_only=False)["hyper_parameters"]
    assert hp["n_strong"] == 2 and hp["fp_weight"] == 0.5 and hp["fp_dropout"] == 0.5
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(ck.parent.parent))
    acc.Reload()
    assert "train/loss_fp" in acc.Tags()["scalars"]


def test_labeled_only_with_ema_teacher(work):
    w, data = work
    out = run(["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/second.yaml",
               "--config", "configs/main_configs/supervised_softmax.yaml", "--config", "configs/ablation_configs/sup_ema.yaml",
               "--data.root", str(data), "--data.label_fraction", "0.0625", "--data.draw", "1",
               "--trainer.max_steps", "4", "--trainer.val_check_interval", "2", "--model.ssl_warmup_steps", "1",
               *CPU], w)
    assert out.count("\n  EMA |") == 2                     # both validations score the EMA copy
    ck = best_ckpt(w / "experiments/supervised_experiments/second_sup_softmax_ema_1_16_draw1")
    run(["scripts/evaluate.py", "--ckpt", str(ck), "--root", str(data), "--num-workers", "0", "--batch-size", "2",
         "--split", "val"], w)
    assert json.loads((ck.parent.parent / "eval_val_teacher.json").read_text())["model"] == "teacher"


def test_run_grid_trains_and_evaluates_teacher_and_student(work):
    w, data = work
    out = run(["scripts/run_grid.py", "--dataset", "second", "--root", str(data), "--config",
               "configs/main_configs/semi_softmax.yaml", "--fractions", "0.25", "--draws", "2", "--",
               "--trainer.max_steps", "4", "--trainer.val_check_interval", "4", "--model.ssl_warmup_steps", "1",
               *CPU], w)
    assert "without failures" in out
    run_dir = w / "experiments/semi_sup_experiments/second_semi_softmax_perhead_1_4_draw2"
    evals = {p.name for p in run_dir.rglob("eval_test_*.json")}
    assert evals == {"eval_test_teacher.json", "eval_test_student.json"}
    table = run(["scripts/collect_results.py"], w)
    assert "| second | semi_softmax_perhead | 1_4 | teacher | 1 |" in table


def test_flops(work):
    w, _ = work
    flops = run(["scripts/count_flops.py", "--dataset", "second", "--size", "64"], w)
    assert "GFLOPs" in flops


def test_main_model_certify_and_train(work):
    """Teacher cache (synthetic) -> certify_pairs (ours and raw VLM) -> train the main model."""
    import numpy as np
    from certscd.conformal.io import cache_path, save_probs
    w, data = work
    cache = w / "vlm_cache" / "teacher"
    rng = np.random.default_rng(0)
    for sid in [p.stem for p in (data / "train" / "A").iterdir()]:
        for d in (1, 2):
            p = rng.dirichlet(np.ones(6), size=(64, 64)).transpose(2, 0, 1)
            save_probs(cache_path(cache, sid, d), p)
    common = ["--root", str(data), "--cache", str(cache), "--fraction", "0.5", "--draw", "0"]
    out = run(["scripts/certify_pairs.py", *common, "--alpha", "0.5", "--alpha-cov", "0.5"], w)
    assert "certified as changed" in out
    run(["scripts/certify_pairs.py", *common, "--mode", "pcc"], w)
    ours = w / "vlm_cache" / "certified" / "second_conformal_a0.5_1_2_draw0"
    raw = w / "vlm_cache" / "certified" / "second_pcc_1_2_draw0"
    unl = (w / "splits/second/draw0/unlabeled_1_2.txt").read_text().split()
    assert len(list(ours.glob("*.npy"))) == len(unl) == len(list(raw.glob("*.npy")))
    base = ["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/second.yaml",
            "--config", "configs/main_configs/semi_softmax.yaml", "--config", "configs/main_configs/semi_vlm.yaml",
            "--data.root", str(data), "--data.label_fraction", "0.5", "--data.draw", "0",
            "--trainer.max_steps", "4", "--trainer.val_check_interval", "2", "--model.ssl_warmup_steps", "1",
            "--model.tau", "0.5", "--data.monitor_size", "4", *CPU]
    out = run(base + ["--data.vlm_maps", str(ours)], w)
    assert "VLM: changes added" in out
    run(base + ["--config", "configs/ablation_configs/vlm_no_add.yaml",
                "--config", "configs/ablation_configs/vlm_singleton_classes.yaml", "--data.vlm_maps", str(ours)], w)
    assert best_ckpt(w / "experiments/semi_sup_experiments"
                     / f"second_semi_softmax_perhead_vlm-{ours.name}_noadd_cls-singletons_tau0.5_1_2_draw0")
    run_dir = w / "experiments/semi_sup_experiments" / f"second_semi_softmax_perhead_vlm-{ours.name}_tau0.5_1_2_draw0"
    assert best_ckpt(run_dir)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(best_ckpt(run_dir).parent.parent))
    acc.Reload()
    assert {"pseudo/vlm_added", "monitor/vlm_set_precision"} <= set(acc.Tags()["scalars"])
    # maps of another split are refused
    proc = subprocess.run([sys.executable, *base[:-len(CPU)], *CPU, "--data.label_fraction", "0.25",
                           "--data.vlm_maps", str(ours)], cwd=w, capture_output=True, text=True)
    assert proc.returncode != 0 and "was made for split" in (proc.stdout + proc.stderr)


def test_main_model_with_checks(work):
    """Certified no-change maps (--alpha-nc) -> training with the class check and the no-change veto."""
    import numpy as np
    from certscd.conformal.io import cache_path, save_probs
    w, data = work
    cache = w / "vlm_cache" / "teacher"
    rng = np.random.default_rng(1)
    for sid in [p.stem for p in (data / "train" / "A").iterdir()]:
        for d in (1, 2):
            if not cache_path(cache, sid, d).is_file():
                save_probs(cache_path(cache, sid, d), rng.dirichlet(np.ones(6), size=(64, 64)).transpose(2, 0, 1))
    out = run(["scripts/certify_pairs.py", "--root", str(data), "--cache", str(cache), "--fraction", "0.5", "--draw", "0",
               "--alpha", "0.5", "--alpha-cov", "0.5", "--alpha-nc", "0.5"], w)
    assert "certified unchanged" in out
    maps = w / "vlm_cache" / "certified" / "second_conformal_a0.5_nc0.5_1_2_draw0"
    base = ["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/second.yaml",
            "--config", "configs/main_configs/semi_softmax.yaml", "--config", "configs/main_configs/semi_vlm_checks.yaml",
            "--data.root", str(data), "--data.label_fraction", "0.5", "--data.draw", "0",
            "--trainer.max_steps", "4", "--trainer.val_check_interval", "2", "--model.ssl_warmup_steps", "1",
            "--model.tau", "0.5", "--data.monitor_size", "4", *CPU]
    out = run(base + ["--data.vlm_maps", str(maps)], w)
    assert "teacher classes vetoed" in out and "teacher 'changed' vetoed" in out
    run_dir = w / "experiments/semi_sup_experiments" / f"second_semi_softmax_perhead_vlm-{maps.name}_cc_nv_tau0.5_1_2_draw0"
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(best_ckpt(run_dir).parent.parent))
    acc.Reload()
    assert {"monitor/vlm_class_veto_precision", "monitor/vlm_nochange_veto_precision"} <= set(acc.Tags()["scalars"])
    # the no-change veto refuses maps made without --alpha-nc
    run(["scripts/certify_pairs.py", "--root", str(data), "--cache", str(cache), "--fraction", "0.5", "--draw", "0",
         "--alpha", "0.5", "--alpha-cov", "0.5"], w)
    old = w / "vlm_cache" / "certified" / "second_conformal_a0.5_1_2_draw0"
    proc = subprocess.run([sys.executable, *base, "--data.vlm_maps", str(old)], cwd=w, capture_output=True, text=True)
    assert proc.returncode != 0 and "--alpha-nc" in (proc.stdout + proc.stderr)


def _fill_cache(cache, data, n_cls, size, seed, img_dir="A", conc=1.0):
    import numpy as np
    from certscd.conformal.io import cache_path, save_probs
    rng = np.random.default_rng(seed)
    for sid in [p.stem for p in (data / "train" / img_dir).iterdir()]:
        for d in (1, 2):
            if not cache_path(cache, sid, d).is_file():
                save_probs(cache_path(cache, sid, d),
                           rng.dirichlet(np.full(n_cls, conc), size=(size, size)).transpose(2, 0, 1))


def test_alpha_probe(work):
    """Offline alpha test: same calibration as certify_pairs.py at the same alpha, and the merged targets
    are the network's targets minus the vetoed pixels plus the added ones."""
    w, data = work
    cache = w / "vlm_cache" / "teacher"
    _fill_cache(cache, data, 6, 64, 2)
    out = run(["scripts/certify_pairs.py", "--root", str(data), "--cache", str(cache), "--fraction", "0.5",
               "--draw", "0", "--alpha", "0.5", "--alpha-cov", "0.5", "--out", str(w / "probe_maps")], w)
    meta = json.loads((w / "probe_maps" / "meta.json").read_text())
    run(["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/second.yaml",
         "--config", "configs/main_configs/supervised_softmax.yaml", "--config", "configs/ablation_configs/sup_ema.yaml",
         "--data.root", str(data), "--data.label_fraction", "0.5", "--data.draw", "0",
         "--trainer.max_steps", "4", "--trainer.val_check_interval", "2", "--model.ssl_warmup_steps", "1", *CPU], w)
    ck = best_ckpt(w / "experiments/supervised_experiments/second_sup_softmax_ema_1_2_draw0")
    out = run(["scripts/alpha_probe.py", "--dataset", "second", "--root", str(data), "--cache", str(cache),
               "--fraction", "0.5", "--draw", "0", "--alphas", "0.5", "0.7", "--alpha-cov", "0.5",
               "--ckpt", str(ck), "--tau", "0.5", "--device", "cpu", "--num-workers", "0", "--batch-size", "2",
               "--out", str(w / "probe.json")], w)
    assert "alpha 0.5: offset" in out
    res = json.loads((w / "probe.json").read_text())
    assert res["offsets"]["0.5"] == pytest.approx(meta["lam_hat"], abs=1e-12)
    rows = next(iter(res["results"].values()))["rows"]
    assert set(rows) == {"-", "0.5", "0.7"}
    none = rows["-"]
    assert none["cert"] == none["added"] == none["veto"] == 0
    val = (w / "splits/second/val.txt").read_text().split()
    assert none["px"] == len(val) * 64 * 64
    for a in ("0.5", "0.7"):
        r = rows[a]
        assert r["added"] + r["veto"] <= r["cert"] and r["cert_ok"] <= r["cert"]
        assert r["target"] == none["target"] - r["veto"] + r["added"]
        assert r["pos"] == none["pos"] + r["added"]
    assert rows["0.7"]["cert"] >= rows["0.5"]["cert"]          # larger alpha: lower offset, more certified


def test_hiucd_mini_certify_train_and_test(tmp_path):
    """Hi-UCD mini end to end, with unlabeled pixels (255) in every label map: splits on the patches (own val
    split), conformal certification, ours trains with the VLM maps, labeled-only trains, and is scored on val
    and test (the unlabeled pixels are left out of the scores)."""
    import numpy as np
    w = tmp_path
    data = make_dataset(w / "HiUCD_mini_512", "hiucd_mini", n_train=10, n_val=2, n_test=2, size=64)
    for d in ("configs", "scripts", "certscd"):
        (w / d).symlink_to(REPO / d)
    out = run(["scripts/make_splits.py", "--dataset", "hiucd_mini", "--root", str(data), "--draws", "0"], w)
    assert "pool : 40 pairs" in out
    cache = w / "vlm_cache" / "teacher"
    _fill_cache(cache, data, 9, 64, 0, img_dir="im1", conc=0.3)
    out = run(["scripts/certify_pairs.py", "--root", str(data), "--dataset", "hiucd_mini", "--cache", str(cache),
               "--fraction", "0.5", "--draw", "0", "--alpha", "0.5", "--alpha-cov", "0.5", "--min-class-pairs", "20"], w)
    assert "certified as changed" in out
    maps = w / "vlm_cache" / "certified" / "hiucd_mini_conformal_a0.5_mp20_1_2_draw0"
    arrs = [np.load(f) for f in maps.glob("*.npy")]
    assert len(arrs) == 20 and all(a.dtype == np.uint16 for a in arrs)    # 9 classes: 16-bit class sets
    base = ["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/hiucd_mini.yaml"]
    common = ["--data.root", str(data), "--data.label_fraction", "0.5", "--data.draw", "0",
              "--trainer.max_steps", "4", "--trainer.val_check_interval", "2",
              "--data.normalization", "imagenet", *CPU]                   # synthetic images: no measured statistics
    out = run(base + ["--config", "configs/main_configs/semi_softmax.yaml", "--config", "configs/main_configs/semi_vlm.yaml",
                      "--model.ssl_warmup_steps", "1", "--model.tau", "0.5", "--data.monitor_size", "4",
                      "--data.vlm_maps", str(maps), *common], w)
    assert "VLM: changes added" in out
    # variant B of stage 3b: the certificate's no-change direction only (no added changes, no veto)
    run(["scripts/certify_pairs.py", "--root", str(data), "--dataset", "hiucd_mini", "--cache", str(cache),
         "--fraction", "0.5", "--draw", "0", "--alpha", "0.5", "--alpha-cov", "0.5", "--alpha-nc", "0.5",
         "--min-class-pairs", "20"], w)
    maps_b = w / "vlm_cache" / "certified" / "hiucd_mini_conformal_a0.5_mp20_nc0.5_1_2_draw0"
    out = run(base + ["--config", "configs/main_configs/semi_softmax.yaml", "--config", "configs/main_configs/semi_vlm_checks.yaml",
                      "--config", "configs/ablation_configs/vlm_no_add.yaml", "--config", "configs/ablation_configs/vlm_no_veto.yaml",
                      "--model.ssl_warmup_steps", "1", "--model.tau", "0.5", "--data.monitor_size", "4",
                      "--data.vlm_maps", str(maps_b), *common], w)
    assert "teacher 'changed' vetoed" in out
    assert best_ckpt(w / "experiments/semi_sup_experiments"
                     / f"hiucd_mini_semi_softmax_perhead_vlm-{maps_b.name}_noadd_noveto_cc_nv_tau0.5_1_2_draw0")
    run(base + ["--config", "configs/main_configs/supervised_softmax.yaml", *common], w)
    ck = best_ckpt(w / "experiments/supervised_experiments/hiucd_mini_sup_softmax_1_2_draw0")
    for split, extra in (("test", []), ("val", ["--split", "val"])):
        run(["scripts/evaluate.py", "--ckpt", str(ck), "--root", str(data), "--num-workers", "0",
             "--batch-size", "2", *extra], w)
        res = json.loads((ck.parent.parent / f"eval_{split}_student.json").read_text())
        assert res["split"] == split and res["pairs"] == 8 and 0.0 <= res["miou"] <= 1.0


def test_semi_never_selects_a_warmup_checkpoint(work):
    """Before the warm-up ends the method is not active: a semi run's best checkpoint is never from then."""
    import re
    w, data = work
    run(["scripts/train.py", "fit", "--config", "configs/base/trainer.yaml", "--config", "configs/base/second.yaml",
         "--config", "configs/main_configs/semi_softmax.yaml", "--data.root", str(data),
         "--trainer.max_steps", "6", "--trainer.val_check_interval", "2", "--model.ssl_warmup_steps", "4",
         "--model.tau", "0.6", *CPU], w)
    ck = best_ckpt(w / "experiments/semi_sup_experiments/second_semi_softmax_perhead_tau0.6_1_8_draw0")
    assert int(re.search(r"best-step(\d+)", ck.name).group(1)) >= 4, ck.name
    # the final step is kept apart (save_last only copies the best checkpoint)
    finals = list(ck.parent.glob("final-step*.ckpt"))
    assert [f.name for f in finals] == ["final-step000006.ckpt"], finals
