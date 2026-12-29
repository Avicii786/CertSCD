"""Shared helpers for the scripts (path setup, small numeric utilities)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def official_train_ids(dataset: str, root: str) -> list[str]:
    from certscd.data.datasets import build_dataset
    return list(build_dataset(dataset, root, split="train", images_only=True).ids)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    uniq, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    avg_rank = upper - (counts - 1) / 2.0          # 1-based average rank of each unique value
    ranks = avg_rank[inverse]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def aurc(reliability: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    if len(reliability) == 0:
        return float("nan")
    order = np.argsort(-np.asarray(reliability, dtype=np.float64), kind="mergesort")
    errors = (~np.asarray(correct, dtype=bool))[order].astype(np.float64)
    risk = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    return float(risk.mean())
