"""Per-image label statistics for the label audit and the split-coverage report.

For each pair, ``pair_histogram`` counts pixels by (label_t1, label_t2) in a
(N+1) x (N+1) matrix:
  * [0, 0]              unchanged pixels
  * [i, j], i, j >= 1   changed pixels, from class i to class j
  * [i, i], i >= 1      "same-class change" (changed, but the same class at both dates)
  * [0, j] / [i, 0]     the two maps disagree on whether the pixel changed
Unlabeled pixels (IGNORE_INDEX at either date, Hi-UCD mini) are not counted; ``_one`` reports
their number separately.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from certscd.constants import IGNORE_INDEX as IGNORE


def pair_histogram(lab1: np.ndarray, lab2: np.ndarray, num_classes: int) -> np.ndarray:
    a, b = lab1.astype(np.int64).ravel(), lab2.astype(np.int64).ravel()
    keep = (a != IGNORE) & (b != IGNORE)
    idx = a[keep] * num_classes + b[keep]
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


_WORKER: dict = {}


def _init_worker(ds, check_bcd: bool) -> None:
    _WORKER["ds"], _WORKER["check_bcd"] = ds, check_bcd


def _one(sample_id: str) -> dict:
    ds, check_bcd = _WORKER["ds"], _WORKER["check_bcd"]
    out = {"id": sample_id, "error": None, "hist": None, "bcd_disagree": None, "ignored": None}
    try:
        lab1, lab2 = ds.load_labels(sample_id)
        out["hist"] = pair_histogram(lab1, lab2, ds.spec.num_classes)
        out["ignored"] = int(((lab1 == IGNORE) | (lab2 == IGNORE)).sum())
        if check_bcd and ds.has_bcd():
            derived = ds.derive_change(lab1, lab2)
            out["bcd_disagree"] = int((ds.load_bcd(sample_id) != derived).sum())
    except Exception as exc:  # recorded, not raised: the audit reports every problem
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def compute_pair_histograms(ds, ids: list[str], *, workers: int = 4, check_bcd: bool = False,
                            progress: bool = True) -> list[dict]:
    """Per-image (label_t1, label_t2) histograms; the dataset is sent to each worker once."""
    results = []

    def consume(it):
        for k, r in enumerate(it, 1):
            results.append(r)
            if progress and k % 200 == 0:
                print(f"  {k}/{len(ids)}", flush=True)

    if workers <= 1:
        _init_worker(ds, check_bcd)
        consume(map(_one, ids))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(ds, check_bcd)) as ex:
            consume(ex.map(_one, ids, chunksize=16))
    return results


__all__ = ["pair_histogram", "compute_pair_histograms"]
