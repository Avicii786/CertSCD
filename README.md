<div align="center">

  <h1>Cert SCD</h1>
  

</div>

## Semi-Supervised Semantic Change Detection via Error-Bounded Pseudo-Labeling

Official PyTorch implementation of **certified semi-supervised SCD (CertSCD)**.

Abstract:

`Semantic change detection (SCD) identifies the
changed regions in bitemporal remote sensing images and their
land-cover categories at both dates, but its pixel-level labels are
expensive to produce. Semi-supervised SCD, which also learns
from unlabeled image pairs through pseudo-labels, has therefore
attracted increasing attention. However, existing methods select
these pseudo-labels by the network’s own confidence, so how
many of them are wrong is unknown, and changes on which the
network is not confident receive none. To address these issues,
this article proposes certified semi-supervised SCD (CertSCD),
an error-bounded pseudo-labeling framework. First, set-based
change certification obtains change pseudo-labels from a frozen
vision–language model (VLM). It calibrates, on the labeled pairs,
the sets of land-cover classes that the VLM cannot rule out
and certifies a pixel as changed only when the sets of the
two dates share no class, so that the expected rate of false
changes is guaranteed not to exceed a level chosen in advance,
without retraining the VLM. Then, certified correction merges
the certified changes into the teacher’s pseudo-labels: it adds
them where the teacher has none, ignores the teacher’s pseudo-
labels that contradict them, and uses the calibrated class sets
as class targets, while the SCD network and its inference cost
remain unchanged. Experiments on SECOND, JL1, and Hi-UCD
mini show that CertSCD achieves the highest separated kappa
(SeK) at every label ratio from 1/16 to 1/2 compared with other
representative SCD networks, with gains of up to 5.60, 8.58,
and 6.02 points, respectively`

![CertSCD framework](assets/framework.png)

## Installation

```bash
git clone https://github.com/Avicii786/CertSCD.git
cd CertSCD
conda create -n certscd python=3.10 -y && conda activate certscd
# install PyTorch (2.7 or newer) for your CUDA version from https://pytorch.org first, then
pip install -r requirements.txt
```

**ImageNet backbone (needed for training only).** Training starts from an ImageNet ResNet-34
(`timm/resnet34.tv_in1k`). Put it in the `pretrained/` folder as `resnet34.safetensors`, the path set in the
configs (`model.backbone_weights`):

```bash
wget https://huggingface.co/timm/resnet34.tv_in1k/resolve/main/model.safetensors -O pretrained/resnet34.safetensors
```

```
CertSCD/
└── pretrained/
    └── resnet34.safetensors
```

**VLM (needed for training only).** Clone [SegEarth-OV](https://github.com/likyoo/SegEarth-OV) and install its
requirements. MMSegmentation is not needed. The SimFeatUp checkpoint used here,
`simfeatup_dev/weights/xclip_jbu_one_million_aid.ckpt`, comes with the repository.

```bash
git clone https://github.com/likyoo/SegEarth-OV.git /path/to/SegEarth-OV
git -C /path/to/SegEarth-OV checkout 3e22a969b32c6d751bdbba64a88a0b670e630f55   # the version used in the paper
export SEG=/path/to/SegEarth-OV
export FEATUP=$SEG/simfeatup_dev/weights/xclip_jbu_one_million_aid.ckpt
```

## Datasets

| Dataset | Download | Image size | Classes |
|---|---|---|---|
| SECOND | [official page](https://captain-whu.github.io/SCD/) | 512 × 512 | 6 |
| JL1 | [FoBa repository](https://github.com/zmoka-zht/FoBa) | 256 × 256 | 5 |
| Hi-UCD mini | [Hi-UCD-S repository](https://github.com/Daisy-7/Hi-UCD-S) | 1024 × 1024, cut into 512 × 512 | 9 |

Expected folder layout (pass the folder with `--data.root`, or set `data.root` in `configs/base/<dataset>.yaml`):

```
SECOND/                          JL1/                            HiUCD_mini_512/
├── train/                       ├── train/                      ├── train/
│   ├── A/  B/                   │   ├── im1/  im2/              │   ├── im1/  im2/
│   └── labelA_rgb/              │   ├── label1/  label2/        │   ├── label1/  label2/
│       labelB_rgb/              │   └── label/                  │   ├── label/
└── test/   (same folders)       └── test/   (same folders)      │   └── mask/
                                                                 ├── val/    (same folders)
                                                                 ├── test/   (same folders)
                                                                 └── patches.csv
```

`A`/`B` and `im1`/`im2` hold the images of the two dates, `labelA_rgb`/`labelB_rgb` the RGB land-cover labels
of SECOND, `label1`/`label2` the index labels and `label` the binary change mask.

Hi-UCD mini is cut into 512 × 512 patches once, from the release as downloaded:

```bash
python scripts/prepare_hiucd_mini.py --src /path/to/Hi-UCD_mini --out data/HiUCD_mini_512
```

**Splits.** The labeled / unlabeled pairs of every label ratio (1/16, 1/8, 1/4, 1/2) and the validation pairs
carved from the training set (SECOND, JL1) are in `splits/`, so every run uses the same pairs. The results
below use draw 0 on SECOND and JL1 and draw 1 on Hi-UCD mini, which has its own validation set.

## Training

Every dataset follows the same three steps. The commands below are for 1/16 of the training pairs labeled
(`--fraction 0.0625`); use 0.125, 0.25 and 0.5 for the other ratios. Run them from the repository root.

### SECOND

```bash
SECOND=data/SECOND

# 1. VLM class probabilities of every training pair (once, GPU)
python scripts/vlm_cache.py --segearth-root $SEG --featup-ckpt $FEATUP \
    --dataset second --root $SECOND --out vlm_cache/second --all-train

# 2. certification of the unlabeled pairs, calibrated on the labeled pairs (CPU)
python scripts/certify_pairs.py --dataset second --root $SECOND --cache vlm_cache/second \
    --fraction 0.0625 --draw 0 --alpha 0.1 --min-class-pairs 20 --out vlm_cache/certified/second_1_16

# 3. training
python scripts/train.py fit \
    --config configs/base/trainer.yaml --config configs/base/second.yaml \
    --config configs/main_configs/semi_softmax.yaml --config configs/framework_configs/unimatch.yaml \
    --config configs/main_configs/semi_vlm.yaml --config configs/base/second_bs4.yaml \
    --data.root $SECOND --data.label_fraction 0.0625 --data.draw 0 --seed_everything 0 \
    --data.vlm_maps vlm_cache/certified/second_1_16
```

`configs/base/second_bs4.yaml` (4 + 4 pairs per iteration) must come last.

### JL1

```bash
JL1=data/JL1

python scripts/vlm_cache.py --segearth-root $SEG --featup-ckpt $FEATUP \
    --dataset jl1 --root $JL1 --out vlm_cache/jl1 --all-train

python scripts/certify_pairs.py --dataset jl1 --root $JL1 --cache vlm_cache/jl1 \
    --fraction 0.0625 --draw 0 --alpha 0.1 --min-class-pairs 20 --out vlm_cache/certified/jl1_1_16

python scripts/train.py fit \
    --config configs/base/trainer.yaml --config configs/base/jl1.yaml \
    --config configs/main_configs/semi_softmax.yaml --config configs/main_configs/semi_vlm.yaml \
    --config configs/framework_configs/unimatch.yaml \
    --data.root $JL1 --data.label_fraction 0.0625 --data.draw 0 --seed_everything 0 \
    --data.vlm_maps vlm_cache/certified/jl1_1_16
```

### Hi-UCD mini


```bash
HIUCD=data/HiUCD_mini_512

python scripts/vlm_cache.py --segearth-root $SEG --featup-ckpt $FEATUP \
    --dataset hiucd_mini --root $HIUCD --out vlm_cache/hiucd_mini --all-train

python scripts/certify_pairs.py --dataset hiucd_mini --root $HIUCD --cache vlm_cache/hiucd_mini \
    --fraction 0.0625 --draw 1 --alpha 0.1 --alpha-nc 0.1 --min-class-pairs 20 \
    --out vlm_cache/certified/hiucd_mini_1_16

python scripts/train.py fit \
    --config configs/base/trainer.yaml --config configs/base/hiucd_mini.yaml \
    --config configs/main_configs/semi_softmax.yaml --config configs/main_configs/semi_vlm_checks.yaml \
    --config configs/ablation_configs/vlm_no_add.yaml --config configs/ablation_configs/vlm_no_veto.yaml \
    --config configs/framework_configs/unimatch.yaml \
    --data.root $HIUCD --data.label_fraction 0.0625 --data.draw 1 --seed_everything 1 \
    --data.vlm_maps vlm_cache/certified/hiucd_mini_1_16
```

Each run is saved in `experiments/semi_sup_experiments/<run name>/version_0/` (labeled-only runs in
`experiments/supervised_experiments/`). The checkpoint with the best
validation SeK of the EMA teacher is kept in `checkpoints/best-*.ckpt`.

## Testing

```bash
python scripts/evaluate.py --ckpt experiments/semi_sup_experiments/<run name>/version_0/checkpoints/best-<...>.ckpt \
    --root $SECOND
```

The EMA teacher is evaluated on the test set, and SeK, mIoU, F<sub>scd</sub> and OA are saved as
`eval_test_teacher.json` in the run's `version_0` folder.

## Trained models (SECOND)

| Labeled pairs | Model | mIoU | SeK | F<sub>scd</sub> | OA |
|---|---|---|---|---|---|
| 1/16 (167) | [certscd_second_1_16.ckpt](https://github.com/Avicii786/CertSCD/releases/download/v1.0/certscd_second_1_16.ckpt) | 69.88 | 17.62 | 57.97 | 85.80 |
| 1/8 (334) | [certscd_second_1_8.ckpt](https://github.com/Avicii786/CertSCD/releases/download/v1.0/certscd_second_1_8.ckpt) | 70.38 | 18.46 | 59.04 | 86.55 |
| 1/4 (668) | [certscd_second_1_4.ckpt](https://github.com/Avicii786/CertSCD/releases/download/v1.0/certscd_second_1_4.ckpt) | 71.30 | 19.85 | 60.22 | 86.86 |
| 1/2 (1,336) | [certscd_second_1_2.ckpt](https://github.com/Avicii786/CertSCD/releases/download/v1.0/certscd_second_1_2.ckpt) | 72.01 | 21.06 | 61.38 | 87.18 |

Download the files into `weights/`, then reproduce a row with:

```bash
python scripts/evaluate.py --ckpt weights/certscd_second_1_16.ckpt --root $SECOND --out results/second_1_16.json
```

## Results on JL1 and Hi-UCD mini

| Dataset | Ratio | mIoU | SeK | F<sub>scd</sub> | OA |
|---|---|---|---|---|---|
| JL1 | 1/16 | 68.32 | 21.14 | 62.90 | 80.67 |
| JL1 | 1/8 | 68.96 | 22.19 | 65.02 | 82.65 |
| JL1 | 1/4 | 69.78 | 24.45 | 67.57 | 83.86 |
| JL1 | 1/2 | 73.45 | 30.93 | 72.65 | 86.16 |
| Hi-UCD mini | 1/16 | 66.08 | 4.01 | 36.16 | 90.01 |
| Hi-UCD mini | 1/8 | 67.99 | 7.46 | 40.59 | 91.13 |
| Hi-UCD mini | 1/4 | 70.57 | 13.68 | 49.40 | 92.11 |
| Hi-UCD mini | 1/2 | 71.91 | 15.00 | 50.48 | 91.84 |

## Baselines and ablations

All of them use the same scripts; add `--config configs/base/second_bs4.yaml` last on SECOND.

| Run | Change to the commands above |
|---|---|
| Labeled only | `main_configs/supervised_softmax.yaml` + `ablation_configs/sup_ema.yaml` instead of the semi-supervised configs, no maps |
| Semi-supervised baseline | `main_configs/semi_softmax.yaml` + `framework_configs/unimatch.yaml`, no `semi_vlm.yaml`, no maps |
| Raw VLM evidence | maps from `certify_pairs.py --mode pcc` (top-1 classes compared, no calibration) |
| Without adding / veto / VLM class targets / set-valued targets | add `ablation_configs/vlm_no_add.yaml`, `vlm_no_veto.yaml`, `vlm_no_class_targets.yaml` or `vlm_singleton_classes.yaml` after `semi_vlm.yaml` |
| Another level α | maps from `certify_pairs.py --alpha <α>` |

## Repository structure

```
certscd/      network, losses, data loading, conformal calibration and certification, training module
configs/      stacked YAML configs: base (trainer, datasets), main, framework, ablation, VLM prompts
scripts/      vlm_cache, certify_pairs, train, evaluate, prepare_hiucd_mini, make_splits, analysis tools
splits/       labeled / unlabeled / validation pairs of every dataset and label ratio
tests/        unit tests and end-to-end tests on small synthetic datasets (pytest -q tests)
```

## Citation

The paper is under review at IEEE Transactions on Geoscience and Remote Sensing.
The BibTeX entry will be added here once it is published.

## Acknowledgements

We thank the authors of [SegEarth-OV](https://github.com/likyoo/SegEarth-OV) (the frozen VLM),
[UniMatch](https://github.com/LiheYoung/UniMatch) (the weak-to-strong training scheme) and
[Bi-SRNet](https://github.com/ggsDing/Bi-SRNet) (the SCD evaluation code) for releasing their code,
and the authors of SECOND, JL1 (FoBa) and Hi-UCD for releasing their datasets.

## License

This project is released under the [MIT License](LICENSE).
