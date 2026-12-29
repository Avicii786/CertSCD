"""Split files: one fixed validation set + nested labeled/unlabeled draws.

Layout (written by ``scripts/make_splits.py``, read by the DataModule)::

    splits/<dataset>/
        val.txt                      SECOND only: carved ONCE from train (fixed seed)
        draw0/labeled_1_16.txt  unlabeled_1_16.txt
              labeled_1_8.txt   unlabeled_1_8.txt
              labeled_1_4.txt   unlabeled_1_4.txt
              labeled_1_2.txt   unlabeled_1_2.txt
        draw1/...
        draw2/...

The validation set is carved with ONE fixed seed and shared by every draw, so the three
draws differ only in which pairs are labeled.

Guarantees (verified when written):
  1. val is disjoint from every labeled and unlabeled set;
  2. labeled(1/16) < labeled(1/8) < labeled(1/4) < labeled(1/2) (nested);
  3. for each fraction, labeled + unlabeled = pool, disjoint.
"""

from __future__ import annotations

import random
from pathlib import Path

FRACTIONS: list[tuple[str, float]] = [("1_16", 1 / 16), ("1_8", 1 / 8), ("1_4", 1 / 4), ("1_2", 1 / 2)]


def fraction_tag(frac: float) -> str:
    if abs(frac - 1.0) < 1e-6:
        return "full"
    for tag, value in FRACTIONS:
        if abs(frac - value) < 1e-6:
            return tag
    raise ValueError(f"unsupported label fraction {frac}; use one of 1/16, 1/8, 1/4, 1/2, 1")


def read_ids(path: str | Path) -> list[str]:
    out = []
    for ln in Path(path).read_text().splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            out.append(Path(s).stem)
    return out


def write_ids(path: str | Path, ids: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(sorted(ids)) + "\n")


def val_path(split_dir: str | Path, dataset: str) -> Path:
    return Path(split_dir) / dataset / "val.txt"


def draw_dir(split_dir: str | Path, dataset: str, draw: int) -> Path:
    return Path(split_dir) / dataset / f"draw{draw}"


def labeled_unlabeled_paths(split_dir: str | Path, dataset: str, draw: int,
                            fraction: float) -> tuple[Path, Path]:
    tag = fraction_tag(fraction)
    d = draw_dir(split_dir, dataset, draw)
    return d / f"labeled_{tag}.txt", d / f"unlabeled_{tag}.txt"


def carve_validation(ids: list[str], *, val_fraction: float = 0.1, seed: int = 0,
                     n_val: int | None = None) -> tuple[list[str], list[str]]:
    """Seeded split of train ids into (val, pool)."""
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    if n_val is None:
        if not 0.0 < val_fraction < 0.5:
            raise ValueError("val_fraction should be a small positive fraction")
        n_val = round(val_fraction * len(order))
    if not 0 < n_val < len(order) // 2:
        raise ValueError(f"n_val={n_val} is not a sensible holdout for {len(order)} ids")
    return order[:n_val], order[n_val:]


def draw_seed(draw: int, attempt: int = 0) -> int:
    """Shuffle seed of a draw: 10_000 + draw, then + 1000 per re-draw (distinct for draws < 1000)."""
    return 10_000 + draw + 1000 * attempt


def make_nested_splits(pool: list[str], draw: int, seed: int | None = None) -> dict[str, tuple[list[str], list[str]]]:
    """{tag: (labeled, unlabeled)}; each labeled set is a prefix of ONE shuffle (nesting).
    The shuffle seed is draw_seed(draw) unless a re-draw gives another one."""
    order = sorted(pool)
    random.Random(draw_seed(draw) if seed is None else seed).shuffle(order)
    n = len(order)
    splits: dict[str, tuple[list[str], list[str]]] = {}
    prev = 0
    for tag, frac in FRACTIONS:
        count = min(max(round(frac * n), prev + 1), n)
        labeled = order[:count]
        lab_set = set(labeled)
        splits[tag] = (sorted(labeled), sorted(i for i in order if i not in lab_set))
        prev = count
    return splits


def verify_splits(splits: dict[str, tuple[list[str], list[str]]], pool: list[str],
                  val: list[str] | None = None) -> None:
    tags = [t for t, _ in FRACTIONS]
    for small, large in zip(tags, tags[1:]):
        assert set(splits[small][0]) <= set(splits[large][0]), f"nesting violated: {small} vs {large}"
    full = set(pool)
    for tag, (lab, unl) in splits.items():
        assert set(lab).isdisjoint(unl), f"{tag}: labeled and unlabeled overlap"
        assert set(lab) | set(unl) == full, f"{tag}: labeled + unlabeled != pool"
        if val:
            assert set(val).isdisjoint(lab) and set(val).isdisjoint(unl), f"{tag}: val overlaps"


__all__ = ["FRACTIONS", "fraction_tag", "read_ids", "write_ids", "val_path", "draw_dir",
           "labeled_unlabeled_paths", "carve_validation", "draw_seed", "make_nested_splits", "verify_splits"]
