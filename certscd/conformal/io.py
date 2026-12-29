"""Teacher-probability cache and the id lists of the offline analysis.

Cache layout: ``<cache_dir>/<sample_id>_t1.npy`` and ``_t2.npy``, each (N, H, W) uint8 holding
round(255 * p), plus ``meta.json`` describing the teacher. 8-bit probabilities are enough for
conformal scores (resolution 1/255) and keep SECOND at about 1.6 MB per image.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from certscd.data.splits import labeled_unlabeled_paths, read_ids, val_path


def cache_path(cache_dir: str | Path, sample_id: str, date: int) -> Path:
    return Path(cache_dir) / f"{sample_id}_t{date}.npy"


def save_probs(path: str | Path, p: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8))


def load_probs(path: str | Path) -> np.ndarray:
    return np.load(path).astype(np.float32) / 255.0


def write_meta(cache_dir: str | Path, meta: dict) -> None:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    (Path(cache_dir) / "meta.json").write_text(json.dumps(meta, indent=2))


def feasibility_ids(split_dir: str | Path, dataset: str, draw: int, fraction: float,
                    eval_set: str = "unlabeled", max_eval: int = 400, seed: int = 0) -> tuple[list[str], list[str]]:
    """Calibration ids = the labeled pairs of (draw, fraction). Evaluation ids = a seeded subset
    of the unlabeled pool of the same split (their labels are held back, used for analysis only),
    or of the validation set. Both scripts of the offline analysis call this, so they always
    agree on the pairs."""
    lab_path, unl_path = labeled_unlabeled_paths(split_dir, dataset, draw, fraction)
    cal = read_ids(lab_path)
    if eval_set == "unlabeled":
        pool = read_ids(unl_path)
    elif eval_set == "val":
        pool = read_ids(val_path(split_dir, dataset))
    else:
        raise ValueError("eval_set must be 'unlabeled' or 'val'")
    pool = sorted(pool)
    random.Random(seed).shuffle(pool)
    ev = pool[:max_eval] if max_eval > 0 else pool
    if set(cal) & set(ev):
        raise ValueError("calibration and evaluation ids overlap")
    return cal, ev


__all__ = ["cache_path", "save_probs", "load_probs", "write_meta", "feasibility_ids"]
