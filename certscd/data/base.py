"""Base class for bi-temporal semantic change detection datasets.

``images_only=True`` loads the two images and NEVER opens a label file (used for the
unlabeled pool: saves I/O and guarantees by construction that no ground truth reaches the
semi-supervised training step).

Design notes:
  * A sample is a dict: ``img_t1, img_t2`` (3,H,W) float, ``label_t1, label_t2``
    (H,W) long with 0 = no change and 1..N = land cover (255 = unlabeled, Hi-UCD mini),
    ``change`` (H,W) long in {0,1} (255 where unlabeled) DERIVED from the semantic maps, and ``name``.
  * Normalisation is per date (dataset statistics) by default.
  * Per-sample transforms run in the DataLoader workers; batch-level operations
    (strong view, CutMix) run on the GPU in the training step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from certscd.constants import IGNORE_INDEX, NO_CHANGE_INDEX, VLM_KEYS, DatasetSpec

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BiTemporalSCD(Dataset):
    """Abstract bi-temporal SCD dataset.

    Subclasses implement :meth:`_list_samples`, :meth:`_load_images` and
    :meth:`_load_labels`.
    """

    def __init__(
        self,
        root: str | Path,
        spec: DatasetSpec,
        *,
        split_file: str | Path | None = None,
        ids: list[str] | None = None,
        normalization: str = "dataset",
        transform=None,
        images_only: bool = False,
        verify_change_agreement: bool = False,
    ) -> None:
        self.root = Path(root)
        self.spec = spec
        self.normalization = normalization
        self.transform = transform
        self.images_only = images_only
        self.verify_change_agreement = verify_change_agreement

        if normalization == "dataset":
            self.mean_t1 = torch.tensor(spec.norm_mean_t1).view(3, 1, 1)
            self.std_t1 = torch.tensor(spec.norm_std_t1).view(3, 1, 1)
            self.mean_t2 = torch.tensor(spec.norm_mean_t2).view(3, 1, 1)
            self.std_t2 = torch.tensor(spec.norm_std_t2).view(3, 1, 1)
        elif normalization == "imagenet":
            m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
            s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
            self.mean_t1 = self.mean_t2 = m
            self.std_t1 = self.std_t2 = s
        else:
            raise ValueError(f"normalization must be 'dataset' or 'imagenet', got {normalization!r}")

        all_ids = self._list_samples()
        id_set = set(all_ids)
        if ids is not None:
            wanted = [Path(str(i)).stem for i in ids]
            source = "explicit id list"
        elif split_file is not None:
            wanted = self._read_split(split_file)
            source = f"split '{split_file}'"
        else:
            wanted = all_ids
            source = "folder scan"
        missing = [i for i in wanted if i not in id_set]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} ids from {source} not found on disk (first few: {missing[:5]})"
            )
        self.ids = list(wanted)
        if not self.ids:
            raise RuntimeError(f"no samples found under {self.root}; check the folder layout")

    # ---- to be implemented by subclasses ----

    def _list_samples(self) -> list[str]:
        raise NotImplementedError

    def _load_images(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (img_t1, img_t2) as (H, W, 3) uint8."""
        raise NotImplementedError

    def _load_labels(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (label_t1, label_t2) as (H, W) int64 (0 = no change, 1..N)."""
        raise NotImplementedError

    # ---- shared machinery ----

    @staticmethod
    def _read_split(split_file: str | Path) -> list[str]:
        out = []
        for ln in Path(split_file).read_text().splitlines():
            s = ln.strip()
            if s and not s.startswith("#"):
                out.append(Path(s).stem)
        return out

    @staticmethod
    def _to_image_tensor(arr: np.ndarray, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)
        return (t - mean) / std

    def derive_change(self, label_t1: np.ndarray, label_t2: np.ndarray) -> np.ndarray:
        """Change map: 1 where a semantic label is not no-change, 0 where both are no-change, and
        IGNORE_INDEX where both maps are IGNORE_INDEX (unlabeled pixels, Hi-UCD mini). A pixel
        unlabeled at one date only is an error (no dataset here has one)."""
        ign1, ign2 = label_t1 == IGNORE_INDEX, label_t2 == IGNORE_INDEX
        if not np.array_equal(ign1, ign2):
            raise ValueError(f"{int((ign1 != ign2).sum())} pixels are unlabeled ({IGNORE_INDEX}) at one date only")
        changed_t1 = (label_t1 != NO_CHANGE_INDEX) & ~ign1
        changed_t2 = (label_t2 != NO_CHANGE_INDEX) & ~ign2
        if self.verify_change_agreement:
            disagree = int((changed_t1 != changed_t2).sum())
            assert disagree == 0, (
                f"change footprints of the two semantic maps disagree at {disagree} pixels; "
                f"re-check the label encoding (scripts/audit_labels.py)"
            )
        change = (changed_t1 | changed_t2).astype(np.int64)
        change[ign1] = IGNORE_INDEX
        return change

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.normalization == "dataset" and not self.spec.stats_measured:
            raise RuntimeError(
                f"{self.spec.name}: the per-date image statistics in certscd/constants.py are stand-ins "
                f"(stats_measured=False). Run scripts/dataset_stats.py --dataset {self.spec.name} and put "
                f"the printed values into the spec before training or testing.")
        sample_id = self.ids[idx]
        img1, img2 = self._load_images(sample_id)
        if img1.shape != img2.shape:
            raise ValueError(f"{sample_id}: image shapes differ {img1.shape} vs {img2.shape}")
        out: dict[str, Any] = {
            "img_t1": self._to_image_tensor(img1, self.mean_t1, self.std_t1),
            "img_t2": self._to_image_tensor(img2, self.mean_t2, self.std_t2),
            "name": sample_id,
        }
        if not self.images_only:
            lab1, lab2 = self._load_labels(sample_id)
            h, w = img1.shape[:2]
            for nm, arr in (("label_t1", lab1), ("label_t2", lab2)):
                if arr.shape[:2] != (h, w):
                    raise ValueError(f"{sample_id}: {nm} shape {arr.shape[:2]} != {(h, w)}")
            out["label_t1"] = torch.from_numpy(lab1.astype(np.int64))
            out["label_t2"] = torch.from_numpy(lab2.astype(np.int64))
            out["change"] = torch.from_numpy(self.derive_change(lab1, lab2))
        maps_dir = getattr(self, "extra_maps_dir", None)       # set by the DataModule (data.vlm_maps)
        if maps_dir is not None:
            f = Path(maps_dir) / f"{sample_id}.npy"
            if not f.is_file():
                raise FileNotFoundError(f"{f}: no certification map for pair {sample_id} (scripts/certify_pairs.py)")
            maps = np.load(f)
            if maps.shape != (len(VLM_KEYS), *img1.shape[:2]):
                raise ValueError(f"{f}: shape {maps.shape}, expected {(len(VLM_KEYS), *img1.shape[:2])}")
            for key, arr in zip(VLM_KEYS, maps):
                out[key] = torch.from_numpy(arr.astype(np.int64))
        if self.transform is not None:
            out = self.transform(out)
        return out


__all__ = ["BiTemporalSCD", "IMAGENET_MEAN", "IMAGENET_STD"]
