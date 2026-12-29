"""SECOND, JL1 and Hi-UCD mini datasets (thin wrappers over FolderLayoutSCD).

Official partitions (the ``split`` argument):
  * SECOND      : train (2,968 pairs) / test (1,694 pairs), with train.txt / test.txt.
                  No official validation split: one is carved from train once,
                  by ``scripts/make_splits.py``.
  * Hi-UCD mini : the release's 300 / 59 / 386 images of 1024 x 1024 (train and val 2017 -> 2018,
                  test 2018 -> 2019), cut into 512 x 512 patches by scripts/prepare_hiucd_mini.py:
                  train 1,200 / val 236 / test 1,544. The official val split is the validation set,
                  so the whole train split is the pool. Layout as JL1; label maps 0..9 with
                  255 = unlabeled, change map 0 / 1 / 255.
  * JL1         : train (4,050 pairs) / test (1,950 pairs), FoBa release, 256 x 256. The release's val/
                  folder is test/ again (.tif images, label1_gray / label2_gray), so it is not a valid split
                  here; validation is carved from train, as for SECOND. Layout: im1, im2, label1, label2
                  (index maps 0..5), label (binary 0/1).

The labeled / unlabeled subsets are always drawn from ``train`` and selected by
id lists (``ids=`` or ``split_file=``). ``test`` is used only for final
evaluation (``scripts/train.py test``).
"""

from __future__ import annotations

from pathlib import Path

from certscd.constants import HIUCD_MINI, JL1, SECOND, get_dataset_spec
from certscd.data.folder_layout import FolderLayoutSCD


class SecondDataset(FolderLayoutSCD):
    VALID_SPLITS = ("train", "test")

    def __init__(self, root: str | Path, *, split: str = "train", **kwargs) -> None:
        super().__init__(root, SECOND, split=split, valid_splits=self.VALID_SPLITS, **kwargs)


class HiUCDMiniDataset(FolderLayoutSCD):
    """Hi-UCD mini cut into 512 x 512 patches (scripts/prepare_hiucd_mini.py): index labels with
    unlabeled pixels (IGNORE_INDEX); its own val split."""
    VALID_SPLITS = ("train", "val", "test")

    def __init__(self, root: str | Path, *, split: str = "train", **kwargs) -> None:
        kwargs.setdefault("im1_dir", "im1")
        kwargs.setdefault("im2_dir", "im2")
        kwargs.setdefault("label1_dir", "label1")
        kwargs.setdefault("label2_dir", "label2")
        kwargs.setdefault("bcd_dir", "label")
        kwargs.setdefault("labels_are_rgb", False)
        kwargs.setdefault("ignore_labels", True)
        super().__init__(root, HIUCD_MINI, split=split, valid_splits=self.VALID_SPLITS, **kwargs)


class JL1Dataset(FolderLayoutSCD):
    """JL1 (FoBa release): 256 x 256 pairs, index labels 0..5. ``val`` (a copy of test) is excluded on purpose."""
    VALID_SPLITS = ("train", "test")

    def __init__(self, root: str | Path, *, split: str = "train", **kwargs) -> None:
        kwargs.setdefault("im1_dir", "im1")
        kwargs.setdefault("im2_dir", "im2")
        kwargs.setdefault("label1_dir", "label1")
        kwargs.setdefault("label2_dir", "label2")
        kwargs.setdefault("bcd_dir", "label")
        kwargs.setdefault("labels_are_rgb", False)
        super().__init__(root, JL1, split=split, valid_splits=self.VALID_SPLITS, **kwargs)


_REGISTRY = {"second": SecondDataset, "jl1": JL1Dataset, "hiucd_mini": HiUCDMiniDataset}


def dataset_class(name: str):
    return _REGISTRY[get_dataset_spec(name).name]


def has_official_val(name: str) -> bool:
    """True when the dataset's own val/ folder is the validation set (a dataset whose class lists
    "val" in VALID_SPLITS: Hi-UCD mini); False when validation is carved from train by
    scripts/make_splits.py (SECOND, JL1)."""
    return "val" in dataset_class(name).VALID_SPLITS


def build_dataset(name: str, root: str | Path, *, split: str, **kwargs) -> FolderLayoutSCD:
    """Factory: ``build_dataset("second", root, split="train", ids=[...])``."""
    return dataset_class(name)(root, split=split, **kwargs)


__all__ = ["SecondDataset", "HiUCDMiniDataset", "JL1Dataset", "dataset_class", "build_dataset",
           "has_official_val"]
