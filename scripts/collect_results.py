"""Collect every evaluation JSON into one table: mean +/- std over draws.

    python scripts/collect_results.py                    # test split, all methods
    python scripts/collect_results.py --split val --model teacher

Scans experiments/**/eval_<split>_<model>.json (written by scripts/evaluate.py).
Groups by dataset, method (run name without the draw; in a VLM run also without its maps' fraction and
draw) and label fraction, and reports SeK / mIoU / Fscd as mean +/- std (sample std over draws; n shown).
If one run directory holds several versions, the newest evaluation is used.
Writes experiments/results_<split>_<model>.csv and prints a markdown table.
"""

import argparse
import os
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[1]   # the repo it is run from (symlinks kept)
FRAC_ORDER = {"1_16": 0, "1_8": 1, "1_4": 2, "1_2": 3, "full": 4}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--model", default="auto", choices=["auto", "student", "teacher"],
                    help="auto: the EMA teacher's evaluation where it exists (semi runs), else the student's")
    ap.add_argument("--exp-dir", default=str(ROOT / "experiments"))
    args = ap.parse_args()

    models = ("teacher", "student") if args.model == "auto" else (args.model,)
    latest: dict[str, tuple[int, float, dict]] = {}
    for rank, who in enumerate(models):       # lower rank wins (teacher before student in auto mode)
        for f in Path(args.exp_dir).rglob(f"eval_{args.split}_{who}.json"):
            run_dir = f.parent.parent.name      # <name>/version_k/eval_*.json -> <name>
            mt = f.stat().st_mtime
            cur = latest.get(run_dir)
            if cur is None or rank < cur[0] or (rank == cur[0] and mt > cur[1]):
                latest[run_dir] = (rank, mt, json.loads(f.read_text()))
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for run, (_, _, res) in latest.items():
        m = re.match(r"(?P<method>.+)_(?P<frac>1_16|1_8|1_4|1_2|full)_draw(?P<draw>\d+)$", run)
        if not m:
            continue
        method = m["method"].removeprefix(f"{res['dataset']}_")
        # a VLM run's name holds its maps' name, which carries the run's own fraction and draw
        # (..._conformal_a0.1_1_16_draw1_um_1_16_draw1): drop that copy so the draws of one method share a row.
        # Maps of another fraction or draw are left in the name, so such a run stays apart.
        method = re.sub(rf"_{m['frac']}_draw{m['draw']}(?=_|$)", "", method)
        groups[(res["dataset"], method, m["frac"])].append(res)

    rows = []
    for (ds, method, frac), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], FRAC_ORDER[kv[0][2]])):
        row = {"dataset": ds, "method": method, "fraction": frac, "n_draws": len(rs),
               "model": "/".join(sorted({r.get("model", "?") for r in rs}))}
        for k in ("sek", "miou", "fscd", "oa"):
            vals = [100 * r[k] for r in rs]
            row[f"{k}_mean"] = statistics.mean(vals)
            row[f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        rows.append(row)
    if not rows:
        raise SystemExit(f"no eval_{args.split}_{{{','.join(models)}}}.json files found under {args.exp_dir}")
    out = Path(args.exp_dir) / f"results_{args.split}_{args.model}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("| dataset | method | fraction | model | n | SeK | mIoU | Fscd |\n|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['dataset']} | {r['method']} | {r['fraction']} | {r['model']} | {r['n_draws']} | "
              f"{r['sek_mean']:.2f} ± {r['sek_std']:.2f} | {r['miou_mean']:.2f} ± {r['miou_std']:.2f} | "
              f"{r['fscd_mean']:.2f} ± {r['fscd_std']:.2f} |")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
