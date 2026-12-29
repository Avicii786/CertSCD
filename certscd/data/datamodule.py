"""LightningDataModule: split files -> labeled / unlabeled / val / monitor / test loaders.

All settings are explicit constructor arguments so LightningCLI can configure them from YAML.

  * labeled   : ``splits/<ds>/draw<d>/labeled_<tag>.txt`` (or the whole pool at fraction 1)
  * unlabeled : ``splits/<ds>/draw<d>/unlabeled_<tag>.txt``, IMAGES ONLY (label files
                are never opened)
  * val       : SECOND, JL1 -> ``splits/<ds>/val.txt`` (carved from train, fixed);
                a dataset with its own val/ folder -> that ``val`` split
  * monitor   : optional, analysis only. ``monitor_size`` unlabeled pairs WITH
                labels, used to measure pseudo-label precision during training.
                Never used for any loss.
  * test      : official ``test`` split, only for ``scripts/train.py test``.
"""

import json
import random
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from certscd.constants import get_dataset_spec
from certscd.data.datasets import build_dataset, has_official_val
from certscd.data.splits import labeled_unlabeled_paths, read_ids, val_path
from certscd.data.transforms import build_train_transform, build_weak_transform


class InfiniteLoader:
    """Cycle a DataLoader forever, keeping its iterator alive across epochs."""

    def __init__(self, loader: DataLoader) -> None:
        self._loader = loader
        self._it = None

    def __iter__(self):
        if self._it is None:
            self._it = iter(self._loader)
        return self

    def __next__(self):
        try:
            return next(self._it)
        except StopIteration:
            self._it = iter(self._loader)
            return next(self._it)

    def __len__(self) -> int:
        return 10 ** 9


class SCDDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataset: str = "second",
        root: Optional[str] = None,
        split_dir: str = "splits",
        draw: int = 0,
        label_fraction: float = 0.125,
        semi: bool = False,
        normalization: str = "dataset",
        labeled_batch_size: int = 8,
        unlabeled_batch_size: int = 8,
        eval_batch_size: int = 4,
        num_workers: int = 4,
        epoch_over: str = "unlabeled",
        hflip: bool = True,
        vflip: bool = True,
        rot90: bool = True,
        p_flip: float = 0.5,
        scale_crop: bool = True,
        scale_min: float = 0.75,
        scale_max: float = 1.25,
        scale_crop_p: float = 0.5,
        train_crop: Optional[int] = None,
        labeled_photometric: bool = False,
        monitor_size: int = 0,
        monitor_seed: int = 0,
        vlm_maps: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.spec = get_dataset_spec(dataset)
        self.dataset = self.spec.name
        if not root:
            raise ValueError("data.root is not set: pass --data.root /path/to/dataset")
        if epoch_over not in ("unlabeled", "labeled"):
            raise ValueError("epoch_over must be 'unlabeled' or 'labeled'")
        self.is_full = abs(label_fraction - 1.0) < 1e-6
        if semi and self.is_full:
            raise ValueError("semi-supervised training needs label_fraction < 1 (no unlabeled pool at 1)")
        if vlm_maps and not semi:
            raise ValueError("data.vlm_maps (certification maps for unlabeled pairs) needs semi: true")
        self.labeled_ds = self.unlabeled_ds = self.val_ds = self.monitor_ds = self.test_ds = None

    def check_vlm_maps(self) -> Path:
        """The certification maps must come from THIS split: same dataset, label fraction and draw
        (they were calibrated on its labeled pairs and cover exactly its unlabeled pairs)."""
        hp = self.hparams
        d = Path(hp.vlm_maps)
        meta_f = d / "meta.json"
        if not meta_f.is_file():
            raise FileNotFoundError(f"data.vlm_maps: {meta_f} not found (run scripts/certify_pairs.py)")
        meta = json.loads(meta_f.read_text())
        if (meta.get("dataset") != self.dataset or int(meta.get("draw", -1)) != hp.draw
                or abs(float(meta.get("fraction", -1)) - hp.label_fraction) > 1e-9):
            raise ValueError(f"data.vlm_maps {d} was made for split {meta.get('dataset')}, fraction "
                             f"{meta.get('fraction')}, draw {meta.get('draw')}; this run is {self.dataset}, "
                             f"fraction {hp.label_fraction}, draw {hp.draw}")
        return d

    # ---- ids ----

    def _official_train_ids(self) -> list[str]:
        return list(build_dataset(self.dataset, self.hparams.root, split="train",
                                  images_only=True).ids)

    def _val_ids(self) -> list[str]:
        f = val_path(self.hparams.split_dir, self.dataset)
        if not f.is_file():
            raise FileNotFoundError(f"validation split not found: {f}. Run scripts/make_splits.py first.")
        return read_ids(f)

    def resolve_ids(self) -> tuple[list[str], list[str]]:
        hp = self.hparams
        if self.is_full:
            train_ids = self._official_train_ids()
            if not has_official_val(self.dataset):
                val = set(self._val_ids())
                train_ids = [i for i in train_ids if i not in val]
            return train_ids, []
        lab, unl = labeled_unlabeled_paths(hp.split_dir, self.dataset, hp.draw, hp.label_fraction)
        for f in (lab, unl):
            if not f.is_file():
                raise FileNotFoundError(f"split file not found: {f}. Run scripts/make_splits.py first.")
        return read_ids(lab), read_ids(unl)

    # ---- Lightning hooks ----

    def setup(self, stage: Optional[str] = None) -> None:
        hp = self.hparams
        if stage in (None, "fit", "validate") and self.labeled_ds is None:
            labeled_ids, unlabeled_ids = self.resolve_ids()
            train_tf = build_train_transform(
                hflip=hp.hflip, vflip=hp.vflip, rot90=hp.rot90, p_flip=hp.p_flip,
                scale_crop=hp.scale_crop, scale_min=hp.scale_min, scale_max=hp.scale_max,
                scale_crop_p=hp.scale_crop_p, train_crop=hp.train_crop,
                labeled_photometric=hp.labeled_photometric)
            self.labeled_ds = build_dataset(self.dataset, hp.root, split="train", ids=labeled_ids,
                                            normalization=hp.normalization, transform=train_tf)
            if hp.semi:
                weak_tf = build_weak_transform(hflip=hp.hflip, vflip=hp.vflip, rot90=hp.rot90,
                                               p_flip=hp.p_flip, train_crop=hp.train_crop)
                self.unlabeled_ds = build_dataset(self.dataset, hp.root, split="train",
                                                  ids=unlabeled_ids, normalization=hp.normalization,
                                                  transform=weak_tf, images_only=True)
                if hp.monitor_size > 0:
                    mon = sorted(unlabeled_ids)
                    random.Random(hp.monitor_seed).shuffle(mon)
                    self.monitor_ds = build_dataset(self.dataset, hp.root, split="train",
                                                    ids=mon[:hp.monitor_size],
                                                    normalization=hp.normalization)
            if hp.vlm_maps:
                maps_dir = self.check_vlm_maps()
                for ds in (self.unlabeled_ds, self.monitor_ds):
                    if ds is not None:
                        ds.extra_maps_dir = maps_dir
            if not has_official_val(self.dataset):
                self.val_ds = build_dataset(self.dataset, hp.root, split="train", ids=self._val_ids(),
                                            normalization=hp.normalization)
            else:
                self.val_ds = build_dataset(self.dataset, hp.root, split="val",
                                            normalization=hp.normalization)
        if stage in (None, "test") and self.test_ds is None:
            self.test_ds = build_dataset(self.dataset, hp.root, split="test",
                                         normalization=hp.normalization)

    # ---- loaders ----

    def _loader(self, ds, *, batch_size: int, shuffle: bool, drop_last: bool) -> DataLoader:
        nw = int(self.hparams.num_workers)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                          num_workers=nw, pin_memory=torch.cuda.is_available(),
                          persistent_workers=nw > 0)

    def train_dataloader(self):
        hp = self.hparams
        labeled = self._loader(self.labeled_ds, batch_size=hp.labeled_batch_size,
                               shuffle=True, drop_last=True)
        if not hp.semi:
            return labeled
        from pytorch_lightning.utilities import CombinedLoader
        unlabeled = self._loader(self.unlabeled_ds, batch_size=hp.unlabeled_batch_size,
                                 shuffle=True, drop_last=True)
        if hp.epoch_over == "unlabeled":
            loaders = {"labeled": InfiniteLoader(labeled), "unlabeled": unlabeled}
        else:
            loaders = {"labeled": labeled, "unlabeled": InfiniteLoader(unlabeled)}
        return CombinedLoader(loaders, mode="min_size")

    def val_dataloader(self):
        bs = self.hparams.eval_batch_size
        loaders = [self._loader(self.val_ds, batch_size=bs, shuffle=False, drop_last=False)]
        if self.monitor_ds is not None:
            loaders.append(self._loader(self.monitor_ds, batch_size=bs, shuffle=False, drop_last=False))
        return loaders

    def test_dataloader(self):
        return self._loader(self.test_ds, batch_size=self.hparams.eval_batch_size,
                            shuffle=False, drop_last=False)


__all__ = ["SCDDataModule", "InfiniteLoader"]
