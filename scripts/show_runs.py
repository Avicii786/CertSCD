"""Print the validation curve and the pseudo-label quality of one or more runs.

    python scripts/show_runs.py experiments/semi_sup_experiments/second_semi_softmax_perhead_um_1_8_draw0 \
                                experiments/semi_sup_experiments/second_semi_softmax_perhead_1_8_draw0

Reads the TensorBoard event files of each run (newest version_k) and prints, per
validation: student SeK, EMA-teacher SeK, and the "monitor" metrics. Those measure the
pseudo-labels the run actually used against the held-back labels of 200 unlabeled pairs
(analysis only, never a loss):

  cov     fraction of pixels that received a change pseudo-label (changed or unchanged)
  prec_c  precision of those change pseudo-labels
  rec_ch  fraction of truly changed pixels that were pseudo-labelled "changed"
  prec_s  precision of the class pseudo-labels (t1 and t2)
  prec_tr precision of full "changed i -> j" pseudo-labels (both classes right)
  same    share of full triplets that are same-class changes (i -> i)
  incons  share of full triplets that are impossible in the run's frame
  cls_cov share of the class slots of truly changed pixels (both dates) that got a class label,
          single-class or set (newer runs only)
  set     share of those slots that got a two-class SET label (class_sets runs)
  set_ok  share of set labels that contain the true class
  vset_ok share of the VLM's set-valued class targets that contain the true class (method runs)
  clv     share of class slots whose teacher class the VLM vetoed (vlm_class_check runs)
  clv_ok  share of those vetoes where the teacher's class was indeed wrong
  ncv     share of monitored pixels whose teacher "changed" the VLM vetoed (vlm_nochange_veto runs)
  ncv_ok  share of those vetoes where the pixel was indeed unchanged
  prec_s / prec_tr count single-class labels only, so they stay comparable across runs.

With --best: one row per run, at the run's best validation step (the step that selects the
checkpoint), with the full validation breakdown of the selected model, including the binary
change precision P_bcd and recall R_bcd behind F1-BCD:

    python scripts/show_runs.py --best experiments/unimatch_v2_bs4/*_1_16_draw0
"""

import argparse
from pathlib import Path

from _common import ROOT  # noqa: F401

COLS = [("val_sek", "SeK"), ("val_teacher_sek", "SeK-T"), ("monitor/coverage_change", "cov"),
        ("monitor/precision_change", "prec_c"), ("monitor/recall_changed", "rec_ch"),
        ("monitor/precision_semantic", "prec_s"), ("monitor/precision_transition", "prec_tr"),
        ("monitor/same_class_change_rate", "same"), ("monitor/inconsistent_rate", "incons"),
        ("monitor/class_coverage_changed", "cls_cov"), ("monitor/set_rate", "set"),
        ("monitor/set_precision", "set_ok"), ("monitor/vlm_set_precision", "vset_ok"),
        ("monitor/vlm_class_veto_rate", "clv"), ("monitor/vlm_class_veto_precision", "clv_ok"),
        ("monitor/vlm_nochange_veto_rate", "ncv"), ("monitor/vlm_nochange_veto_precision", "ncv_ok")]


BEST = [("sek", "SeK"), ("fscd", "Fscd"), ("f1_bcd", "F1bcd"), ("precision_bcd", "P_bcd"),
        ("recall_bcd", "R_bcd"), ("iou_change", "IoUch"), ("miou", "mIoU"), ("oa", "OA")]
BEST_MON = [("monitor/precision_change", "prec_c"), ("monitor/recall_changed", "rec_ch"),
            ("monitor/precision_semantic", "prec_s")]


def load(run: Path, cols=None) -> dict[str, dict[int, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    versions = sorted(run.glob("version_*"), key=lambda p: int(p.name.split("_")[1]))
    if not versions:
        raise SystemExit(f"no version_* folder under {run}")
    acc = EventAccumulator(str(versions[-1]), size_guidance={"scalars": 0})
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    want = [t for t, _ in COLS] if cols is None else cols
    return {t: {e.step: e.value for e in acc.Scalars(t)} for t in want if t in tags}


def show_best(runs: list[Path]) -> None:
    tags = [f"{p}{k}" for p in ("val_", "val_teacher_") for k, _ in BEST] + ["val_select_sek"]
    tags += [t for t, _ in BEST_MON]
    head = f"{'run':<52} {'step':>6} " + " ".join(f"{n:>6}" for _, n in BEST + BEST_MON)
    print(head + "\n" + "-" * len(head))
    for run in runs:
        data = load(run, tags)
        sel = data.get("val_select_sek") or data.get("val_teacher_sek") or data.get("val_sek")
        if not sel:
            print(f"{run.name:<52} (no validation yet)")
            continue
        step = max(sel.items(), key=lambda kv: kv[1])[0]
        pre = "val_teacher_" if data.get("val_teacher_sek", {}).get(step) is not None and \
            abs(data["val_teacher_sek"][step] - sel[step]) < 1e-9 else "val_"
        cells = []
        for t in [pre + k for k, _ in BEST] + [t for t, _ in BEST_MON]:
            v = data.get(t, {}).get(step)
            cells.append(f"{'-':>6}" if v is None else f"{100 * v:6.2f}")
        print(f"{run.name:<52} {step:>6} " + " ".join(cells))
    print("\nSeK..OA: the selected model on validation | prec_c, rec_ch, prec_s: its pseudo-labels "
          "(monitor) at that step")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (the ones that contain version_k)")
    ap.add_argument("--best", action="store_true", help="one row per run at its best validation step")
    args = ap.parse_args()
    if args.best:
        show_best([Path(r) for r in args.runs if any(Path(r).glob("version_*"))])
        return
    for r in args.runs:
        run = Path(r)
        data = load(run)
        steps = sorted(data.get("val_sek", {}))
        cols = [(t, n) for t, n in COLS if t in data]
        print(f"\n{run.name}")
        head = f"{'step':>6} | " + " | ".join(f"{n:>7}" for _, n in cols)
        print(head + "\n" + "-" * len(head))
        for s in steps:
            cells = []
            for t, _ in cols:
                v = data[t].get(s)
                cells.append(f"{'':>7}" if v is None else f"{100 * v:7.2f}")
            print(f"{s:>6} | " + " | ".join(cells))
        for t, n in (("val_sek", "student"), ("val_teacher_sek", "teacher")):
            if t in data and data[t]:
                best = max(data[t].items(), key=lambda kv: kv[1])
                print(f"best {n} SeK {100 * best[1]:.2f} at step {best[0]}")


if __name__ == "__main__":
    main()
