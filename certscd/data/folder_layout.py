"""Shared on-disk layout of the SCD datasets (SECOND; JL1 and Hi-UCD mini with their own folder names).

    <root>/<split>/
        A            T1 image (RGB png)
        B            T2 image (RGB png)
        labelA_rgb   T1 semantic label, RGB-coloured by the dataset colormap
        labelB_rgb   T2 semantic label, RGB-coloured by the dataset colormap
        label_bcd    binary change map (provided; used only for cross-checks)

Ids come from an explicit id list / split file, else an official
``<root>/<split>.txt`` if present, else a scan of the image folder.

The colour lookup table is built once in __init__, and images / labels are loaded by
separate methods so that the unlabeled pool never opens a label file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from certscd.constants import IGNORE_INDEX, DatasetSpec
from certscd.data.base import BiTemporalSCD


class FolderLayoutSCD(BiTemporalSCD):
    def __init__(
        self,
        root: str | Path,
        spec: DatasetSpec,
        *,
        split: str,
        valid_splits: tuple[str, ...],
        use_split_txt: bool = True,
        split_file: str | Path | None = None,
        ids: list[str] | None = None,
        transform=None,
        images_only: bool = False,
        im1_dir: str = "A",
        im2_dir: str = "B",
        label1_dir: str = "labelA_rgb",
        label2_dir: str = "labelB_rgb",
        bcd_dir: str = "label_bcd",
        image_suffix: str = ".png",
        label_suffix: str = ".png",
        labels_are_rgb: bool = True,
        ignore_labels: bool = False,
        normalization: str = "dataset",
        cross_check_bcd: bool = False,
        verify_change_agreement: bool = False,
    ) -> None:
        if split not in valid_splits:
            raise ValueError(f"split must be one of {valid_splits}, got {split!r}")
        self.split = split
        self._split_root = Path(root) / split
        self._im1_dir, self._im2_dir = im1_dir, im2_dir
        self._label1_dir, self._label2_dir = label1_dir, label2_dir
        self._bcd_dir = bcd_dir
        self._image_suffix, self._label_suffix = image_suffix, label_suffix
        self._labels_are_rgb = labels_are_rgb
        self._ignore_labels = ignore_labels      # index labels may hold IGNORE_INDEX (unlabeled pixels)
        self._cross_check_bcd = cross_check_bcd

        resolved_split_file = split_file
        if resolved_split_file is None and ids is None and use_split_txt:
            txt = Path(root) / f"{split}.txt"
            if txt.is_file():
                resolved_split_file = txt

        # RGB -> index lookup: pack colours into ints, keep sorted for searchsorted.
        codes = sorted(((r << 16) | (g << 8) | b, idx) for idx, (r, g, b) in enumerate(spec.colormap))
        self._lut_codes = np.array([c for c, _ in codes], dtype=np.int64)
        self._lut_index = np.array([i for _, i in codes], dtype=np.int64)

        super().__init__(
            root, spec,
            split_file=resolved_split_file, ids=ids, normalization=normalization,
            transform=transform, images_only=images_only,
            verify_change_agreement=verify_change_agreement,
        )

    # ---- directories ----

    def _dir(self, name: str) -> Path:
        return self._split_root / name

    def _list_samples(self) -> list[str]:
        im_dir = self._dir(self._im1_dir)
        if not im_dir.is_dir():
            contents = (sorted(p.name for p in self._split_root.iterdir())
                        if self._split_root.is_dir() else "SPLIT DIR MISSING")
            raise FileNotFoundError(
                f"image folder not found: {im_dir}\n{self._split_root} contains: {contents}"
            )
        return sorted(p.stem for p in im_dir.iterdir()
                      if p.suffix.lower() == self._image_suffix.lower())

    # ---- IO ----

    @staticmethod
    def _read_image(path: Path) -> np.ndarray:
        with Image.open(path) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8)

    def _read_label(self, path: Path) -> np.ndarray:
        with Image.open(path) as im:
            if self._labels_are_rgb:
                return self.rgb_label_to_index(np.array(im.convert("RGB"), dtype=np.uint8))
            return self.index_label(np.array(im), path)

    def index_label(self, arr: np.ndarray, path: Path | str = "") -> np.ndarray:
        """Single-channel index label -> (H, W) int64. The array is used as stored (mode L, P, I;16:
        no colour conversion, which would turn palette indices into grey levels); an RGB file is
        accepted only if its three channels are equal. Raises on values outside 0..N (and IGNORE_INDEX
        for a dataset with unlabeled pixels, ignore_labels=True)."""
        if arr.ndim == 3:
            if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2])):
                raise ValueError(f"{path}: expected a single-channel index label, got {arr.shape[-1]} "
                                 f"different channels")
            arr = arr[..., 0]
        lab = arr.astype(np.int64)
        bad = (lab < 0) | (lab > self.spec.num_lulc)
        if self._ignore_labels:
            bad &= lab != IGNORE_INDEX
        if bad.any():
            raise ValueError(f"{path}: {int(bad.sum())} pixels outside 0..{self.spec.num_lulc} "
                             f"(values {np.unique(lab[bad])[:10].tolist()})")
        return lab

    def rgb_label_to_index(self, rgb: np.ndarray) -> np.ndarray:
        """RGB label -> class index (vectorised). Raises on any unknown colour."""
        code = ((rgb[..., 0].astype(np.int64) << 16)
                | (rgb[..., 1].astype(np.int64) << 8)
                | rgb[..., 2].astype(np.int64))
        pos = np.searchsorted(self._lut_codes, code).clip(0, len(self._lut_codes) - 1)
        ok = self._lut_codes[pos] == code
        if not ok.all():
            bad = np.unique(rgb[~ok].reshape(-1, 3), axis=0)
            raise ValueError(
                f"{int((~ok).sum())} pixels do not match the {self.spec.name} colormap. "
                f"Unmatched colours (first 10): {bad[:10].tolist()}"
            )
        return self._lut_index[pos]

    def _load_images(self, sample_id: str):
        img1 = self._read_image(self._dir(self._im1_dir) / f"{sample_id}{self._image_suffix}")
        img2 = self._read_image(self._dir(self._im2_dir) / f"{sample_id}{self._image_suffix}")
        return img1, img2

    def _load_labels(self, sample_id: str):
        lab1 = self._read_label(self._dir(self._label1_dir) / f"{sample_id}{self._label_suffix}")
        lab2 = self._read_label(self._dir(self._label2_dir) / f"{sample_id}{self._label_suffix}")
        if self._cross_check_bcd:
            bcd = self.load_bcd(sample_id)
            derived = self.derive_change(lab1, lab2)
            disagree = int((bcd != derived).sum())
            assert disagree == 0, (
                f"{sample_id}: label_bcd disagrees with the change derived from the semantic "
                f"maps at {disagree} pixels (scripts/audit_labels.py)"
            )
        return lab1, lab2

    # ---- public helpers (audit / coverage scripts) ----

    def load_labels(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Read ONLY the two semantic label maps of one id (no images)."""
        return self._load_labels(sample_id)

    def load_bcd(self, sample_id: str) -> np.ndarray:
        """Read the provided binary change map as {0,1} int64 (IGNORE_INDEX kept as such when
        ignore_labels=True: the change map of Hi-UCD mini is 0 / 1 / 255)."""
        path = self._dir(self._bcd_dir) / f"{sample_id}{self._label_suffix}"
        if not path.is_file():
            raise FileNotFoundError(f"binary change map missing: {path}")
        with Image.open(path) as im:
            a = np.array(im.convert("L"), dtype=np.int64)
        out = (a > 0).astype(np.int64)
        if self._ignore_labels:
            out[a == IGNORE_INDEX] = IGNORE_INDEX
        return out

    def has_bcd(self) -> bool:
        return self._dir(self._bcd_dir).is_dir()


__all__ = ["FolderLayoutSCD"]
