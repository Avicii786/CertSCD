"""Dataset constants: the single source of truth for class definitions.

Label convention (SECOND, JL1, Hi-UCD mini):
  * index 0                -> no change
  * indices 1..N           -> land-cover classes (N = 6 SECOND, N = 5 JL1, N = 9 Hi-UCD mini),
                              annotated ONLY on changed pixels (Hi-UCD mini also labels unchanged
                              pixels; scripts/prepare_hiucd_mini.py keeps those classes aside).
  * IGNORE_INDEX (255)     -> unlabeled pixel (Hi-UCD mini only), at both dates: no change target,
                              no class target, not scored, not used in calibration.

Two different counts are used throughout the code base; mixing them up is the
most common off-by-one bug in SCD code:

  * ``num_classes`` = N + 1 : label values in the maps (includes no-change). Used
                              by the SCD metrics, which score the 7-class (SECOND),
                              6-class (JL1) or 10-class (Hi-UCD mini) maps.
  * ``num_lulc``    = N     : land-cover classes. This is the output width of
                              the semantic head and the side of the N x N
                              transition matrix (class i at t1, class j at t2).

Nothing in this module imports torch.
"""

from __future__ import annotations

from dataclasses import dataclass

# Index of the "no change" class in every label map.
NO_CHANGE_INDEX: int = 0

# Ignore value for targets (padding from scale-crop, rejected pseudo-labels,
# semantic targets on unchanged pixels) and for unlabeled pixels in the label maps of
# Hi-UCD mini. No dataset colormap contains an ignore colour, so ignore is carried by index only.
IGNORE_INDEX: int = 255

# Per-pair certification maps of the VLM teacher (scripts/certify_pairs.py), loaded for unlabeled
# pairs when data.vlm_maps is set: certified change (0/1) and the class-set bitmask of each date
# (bit c = class c in the set). Moved by every geometric transform like label maps.
VLM_KEYS: tuple[str, str, str] = ("vlm_cert", "vlm_bits1", "vlm_bits2")
# The bitmask maps are padded with 0 (= no set), never with IGNORE_INDEX: from N = 8 classes on, 255
# is a real set (classes 0-7). They are stored as uint8 for N <= 8 and uint16 up to MAX_SET_CLASSES.
VLM_BITS_KEYS: tuple[str, str] = ("vlm_bits1", "vlm_bits2")
MAX_SET_CLASSES: int = 16


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable description of an SCD dataset's label space.

    ``mean_t1 / std_t1 / mean_t2 / std_t2`` are per-date RGB statistics on the
    0-255 scale. They are the values used in the Bi-SRNet / SCanNet code bases
    (computed by those authors on each dataset), so using them keeps our input
    normalisation identical to the main baselines. Each date is normalised with
    its own statistics.
    """

    name: str
    classes: tuple[str, ...]
    colormap: tuple[tuple[int, int, int], ...]
    mean_t1: tuple[float, float, float]
    std_t1: tuple[float, float, float]
    mean_t2: tuple[float, float, float]
    std_t2: tuple[float, float, float]
    # False while mean/std are stand-ins that have not been measured on the dataset yet: images can
    # then not be normalised with normalization="dataset" (data/base.py refuses; run
    # scripts/dataset_stats.py and put its values here). Splits, label audits and the VLM teacher
    # (which uses its own CLIP normalisation) work either way.
    stats_measured: bool = True

    # ---- derived quantities ----

    @property
    def num_classes(self) -> int:
        """Label values in the maps, INCLUDING no-change (N + 1)."""
        return len(self.classes)

    @property
    def num_lulc(self) -> int:
        """N: land-cover classes, EXCLUDING no-change. Semantic-head width."""
        return self.num_classes - 1

    @property
    def lulc_classes(self) -> tuple[str, ...]:
        return self.classes[1:]

    @property
    def norm_mean_t1(self) -> tuple[float, ...]:
        return tuple(v / 255.0 for v in self.mean_t1)

    @property
    def norm_std_t1(self) -> tuple[float, ...]:
        return tuple(v / 255.0 for v in self.std_t1)

    @property
    def norm_mean_t2(self) -> tuple[float, ...]:
        return tuple(v / 255.0 for v in self.mean_t2)

    @property
    def norm_std_t2(self) -> tuple[float, ...]:
        return tuple(v / 255.0 for v in self.std_t2)

    def validate(self) -> None:
        """Raise AssertionError on any inconsistency (called at import time)."""
        assert len(self.classes) == len(self.colormap), (
            f"[{self.name}] classes and colormap length mismatch"
        )
        assert self.num_classes >= 3, f"[{self.name}] need no-change + >= 2 LULC classes"
        assert self.classes[NO_CHANGE_INDEX].lower() in {
            "unchanged", "no change", "nochange", "no_change"
        }, f"[{self.name}] index {NO_CHANGE_INDEX} must be the no-change class"
        assert len(set(self.colormap)) == len(self.colormap), f"[{self.name}] duplicate colours"
        assert self.num_lulc <= MAX_SET_CLASSES, (
            f"[{self.name}] {self.num_lulc} classes: the class-set bitmask holds at most {MAX_SET_CLASSES}"
        )
        for rgb in self.colormap:
            assert len(rgb) == 3 and all(0 <= v <= 255 for v in rgb), (
                f"[{self.name}] bad RGB triplet {rgb}"
            )
        for field_name in ("mean_t1", "std_t1", "mean_t2", "std_t2"):
            vals = getattr(self, field_name)
            assert len(vals) == 3 and all(0.0 < v <= 255.0 for v in vals), (
                f"[{self.name}] {field_name}={vals} must be 3 values on the 0-255 scale"
            )


# ==============================================================================
# SECOND: 0.5-3 m aerial, 512x512, N = 6 land-cover classes
# ==============================================================================
SECOND = DatasetSpec(
    name="second",
    classes=(
        "unchanged",       # 0
        "water",           # 1
        "ground",          # 2  (non-vegetated ground surface)
        "low vegetation",  # 3
        "tree",            # 4
        "building",        # 5
        "sports field",    # 6  (playground)
    ),
    colormap=(
        (255, 255, 255),
        (0, 0, 255),
        (128, 128, 128),
        (0, 128, 0),
        (0, 255, 0),
        (128, 0, 0),
        (255, 0, 0),
    ),
    mean_t1=(113.40, 114.08, 116.45),
    std_t1=(48.30, 46.27, 48.14),
    mean_t2=(111.07, 114.04, 118.18),
    std_t2=(49.41, 47.01, 47.94),
)

# ==============================================================================
# Hi-UCD mini: 0.1 m aerial (Tallinn), the release's 1024 x 1024 images cut into 512 x 512
# patches by scripts/prepare_hiucd_mini.py; N = 9; unlabeled pixels = IGNORE_INDEX
# ==============================================================================
HIUCD_MINI = DatasetSpec(
    name="hiucd_mini",
    classes=(
        "unchanged",     # 0
        "water",         # 1
        "grass",         # 2
        "building",      # 3
        "green house",   # 4
        "road",          # 5
        "bridge",        # 6
        "others",        # 7
        "bare land",     # 8
        "woodland",      # 9
    ),
    colormap=(           # for figures only: the label files are index maps
        (255, 255, 255),
        (0, 0, 255),
        (0, 255, 0),
        (128, 0, 0),
        (255, 165, 0),
        (128, 128, 128),
        (255, 255, 0),
        (255, 0, 0),
        (160, 82, 45),
        (0, 128, 0),
    ),
    # Per-date statistics of the 1200-pair training pool (scripts/dataset_stats.py).
    mean_t1=(110.56, 114.58, 102.12),
    std_t1=(45.78, 46.03, 45.82),
    mean_t2=(116.23, 119.77, 106.37),
    std_t2=(47.69, 48.14, 45.52),
    stats_measured=True,
)

# ==============================================================================
# JL1 (FoBa release, arXiv 2509.15788): Jilin-1 satellite, 0.75 m, 256x256, N = 5 classes
# ==============================================================================
# A farmland change benchmark: every change has cropland at one date (8 change types: cropland <-> road,
# forest-grassland, building, other). Labels are single-channel index maps (label1 / label2: 0 = no
# change, 1..5 on changed pixels). The release names no classes; the names were read from the labels:
# 1 is in every change type; 3 is dark tree cover; 4 is roofs in small regions; of 2 and 5, the more
# elongated one is road. "other" is non-vegetated ground surface. The val/
# folder of the release is test/ again (.tif images, grey labels, pixel-identical) and is never used:
# validation is carved from train (scripts/make_splits.py), as for SECOND.
JL1 = DatasetSpec(
    name="jl1",
    classes=(
        "unchanged",          # 0
        "cropland",           # 1
        "road",               # 2
        "forest-grassland",   # 3
        "building",           # 4
        "other",              # 5  (non-vegetated ground surface)
    ),
    colormap=(                # for figures only: the label files are index maps
        (255, 255, 255),
        (255, 215, 0),
        (128, 128, 128),
        (0, 128, 0),
        (200, 0, 0),
        (160, 82, 45),
    ),
    # Per-date statistics of the 3645-pair training pool (scripts/dataset_stats.py).
    mean_t1=(76.82, 75.66, 69.09),
    std_t1=(43.31, 40.18, 39.20),
    mean_t2=(94.29, 90.98, 81.28),
    std_t2=(47.43, 43.04, 42.74),
    stats_measured=True,
)

DATASETS: dict[str, DatasetSpec] = {SECOND.name: SECOND, JL1.name: JL1, HIUCD_MINI.name: HIUCD_MINI}


def get_dataset_spec(name: str) -> DatasetSpec:
    """Return the DatasetSpec for ``name`` (case-insensitive, '-' == '_')."""
    key = name.strip().lower().replace("-", "_")
    if key not in DATASETS:
        raise KeyError(f"unknown dataset '{name}'. Registered: {sorted(DATASETS)}")
    return DATASETS[key]


for _spec in DATASETS.values():
    _spec.validate()


__all__ = [
    "NO_CHANGE_INDEX", "IGNORE_INDEX", "DatasetSpec", "SECOND",
    "HIUCD_MINI", "JL1", "DATASETS", "get_dataset_spec", "VLM_KEYS", "VLM_BITS_KEYS", "MAX_SET_CLASSES",
]
