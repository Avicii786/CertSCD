"""Train / validate / test with LightningCLI and stacked YAML configs.

Run from the repository root (the CertSCD folder). Configs stack left to right; later
files override earlier ones, and any value can be overridden on the command line:

    # B1 = UniMatch-SCD, SECOND, 1/8 labeled, draw 0
    python scripts/train.py fit \
        --config configs/base/trainer.yaml \
        --config configs/base/second.yaml \
        --config configs/main_configs/semi_softmax.yaml \
        --config configs/framework_configs/unimatch.yaml \
        --data.root ~/data/SECOND --data.label_fraction 0.125 --data.draw 0 --seed_everything 0

    # an ablation is one more overlay
        ... --config configs/ablation_configs/no_sc.yaml

    # test a finished run (writes test_metrics.json next to the logs)
    python scripts/train.py test --config <run_dir>/config.yaml --ckpt_path <run_dir>/checkpoints/<best>.ckpt

Links: ``data.dataset`` is copied into ``model.dataset`` and ``model.semi`` into
``data.semi``, so each is set in exactly one place. A logger ``name: auto`` is
replaced by ``<dataset>_<method>_<fraction>_draw<d>``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from pytorch_lightning.cli import LightningCLI  # noqa: E402

from certscd.data import SCDDataModule  # noqa: E402
from certscd.data.splits import fraction_tag  # noqa: E402
from certscd.engine import SCDModule  # noqa: E402


def run_name(cfg) -> str:
    m, d = cfg.model, cfg.data
    if m.semi:
        method = f"semi_{m.rule}"
        if m.class_sets:                          # two-class set labels (ablation)
            method += "_sets"
    else:
        method = "sup_softmax"
        if m.ema_teacher:
            method += "_ema"
    if m.lambda_sc == 0:          # SC loss is part of the default recipe
        method += "_nosc"
    if m.frame == "strict":
        method += "_strict"
    if m.semi and m.vlm_merge:                                # the method: certified VLM changes merged
        maps = str(d.vlm_maps or "").rstrip("/").split("/")[-1]
        method += f"_vlm-{maps}" if maps else "_vlm"
        if not m.vlm_add:
            method += "_noadd"                                # ablation: the VLM does not add changes
        if not m.vlm_veto:
            method += "_noveto"                               # ablation: no veto of the teacher's "unchanged"
        if m.vlm_class_targets != "sets":
            method += f"_cls-{m.vlm_class_targets}"           # ablation: VLM class targets reduced or off
        if m.vlm_class_check:
            method += "_cc"                                   # VLM checks the teacher's class labels
        if m.vlm_nochange_veto:
            method += "_nv"                                   # certified no-change vetoes the teacher's "changed"
    if m.semi and (m.n_strong > 1 or m.fp_weight > 0):     # UniMatch-style streams
        um = m.n_strong == 2 and m.fp_weight == 0.5 and m.fp_dropout == 0.5
        method += "_um" if um else f"_s{m.n_strong}fp{m.fp_weight:g}"
    if m.semi and abs(m.tau - 0.95) > 1e-9:                # pseudo-label confidence threshold, if not the default
        method += f"_tau{m.tau:g}"
    if getattr(m, "output_stride", 32) != 32:              # encoder with deep features at stride 8 / 16
        method += f"_os{m.output_stride}"
    if getattr(m, "input_size", None):                     # images resized inside the network
        method += f"_in{m.input_size}"
    if not getattr(d, "scale_crop", True):                 # labeled pairs: rotations and flips only
        method += "_noscale"
    return f"{d.dataset}_{method}_{fraction_tag(d.label_fraction)}_draw{d.draw}"


class SCDCLI(LightningCLI):
    def add_arguments_to_parser(self, parser) -> None:
        parser.link_arguments("data.dataset", "model.dataset")
        parser.link_arguments("model.semi", "data.semi")

    def before_instantiate_classes(self) -> None:
        cfg = self.config[self.subcommand] if self.subcommand else self.config
        logger = cfg.trainer.get("logger")
        init_args = getattr(logger, "init_args", None) if logger not in (None, True, False) else None
        if init_args is not None and getattr(init_args, "name", None) == "auto":
            init_args.name = run_name(cfg)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    SCDCLI(SCDModule, SCDDataModule, save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    main()
