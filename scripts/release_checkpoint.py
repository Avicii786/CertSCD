"""Make a release copy of a training checkpoint for scripts/evaluate.py.

    python scripts/release_checkpoint.py --ckpt <run>/version_0/checkpoints/best-....ckpt \
        --out weights/certscd_second_1_16.ckpt

Keeps the network weights (student and EMA teacher) and the settings that scripts/evaluate.py reads;
drops the optimizer, scheduler, loop and callback states, and replaces the local paths of the run
(data root, certification maps) by null. Checkpoints written before the package was renamed
(conf_scd -> certscd) are read too. The result is checked by loading it back as scripts/evaluate.py does.
"""

import argparse
import hashlib
import pickle
from pathlib import Path

import torch
from _common import ROOT  # noqa: F401  (puts the repository root on sys.path)

from certscd.engine import SCDModule

KEEP = ("state_dict", "hyper_parameters", "hparams_name", "datamodule_hyper_parameters",
        "datamodule_hparams_name", "pytorch-lightning_version", "global_step", "epoch")
LOCAL_PATHS = ("root", "vlm_maps")


class _RenamingUnpickler(pickle.Unpickler):
    """Reads objects pickled under the old package name conf_scd as certscd objects."""

    def find_class(self, module, name):
        if module == "conf_scd" or module.startswith("conf_scd."):
            module = "certscd" + module[len("conf_scd"):]
        return super().find_class(module, name)


class _PickleModule:
    Unpickler = _RenamingUnpickler

    @staticmethod
    def load(f, **kwargs):
        return _RenamingUnpickler(f, **kwargs).load()


def _renamed(value):
    """The same settings with the old package name conf_scd replaced in every string."""
    if isinstance(value, str):
        return value.replace("conf_scd", "certscd")
    if isinstance(value, dict):
        return type(value)((k, _renamed(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value)(_renamed(v) for v in value)
    return value


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint written by scripts/train.py")
    ap.add_argument("--out", required=True, help="release file to write")
    args = ap.parse_args()

    src = Path(args.ckpt)
    ckpt = torch.load(src, map_location="cpu", weights_only=False, pickle_module=_PickleModule)
    missing = [k for k in ("state_dict", "hyper_parameters") if k not in ckpt]
    if missing:
        raise SystemExit(f"{src}: not a training checkpoint of scripts/train.py (missing {missing})")
    slim = {k: ckpt[k] for k in KEEP if k in ckpt}
    dm = dict(slim.get("datamodule_hyper_parameters") or {})
    for k in LOCAL_PATHS:
        if k in dm:
            dm[k] = None
    slim["datamodule_hyper_parameters"] = _renamed(dm)
    hp = dict(slim["hyper_parameters"])
    hp["backbone_weights"] = None            # the ImageNet file is not needed: the weights are in state_dict
    slim["hyper_parameters"] = hp = _renamed(hp)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, out)

    back = torch.load(out, map_location="cpu", weights_only=False)      # plain load, as evaluate.py does
    same = all(torch.equal(back["state_dict"][k], v) for k, v in ckpt["state_dict"].items())
    if not same or set(back["state_dict"]) != set(ckpt["state_dict"]):
        raise SystemExit("the release file does not hold the same weights")
    module = SCDModule.load_from_checkpoint(str(out), map_location="cpu", backbone_weights=None)  # as evaluate.py
    loaded = module.state_dict()
    if any(not torch.equal(loaded[k], v) for k, v in back["state_dict"].items()):
        raise SystemExit("SCDModule.load_from_checkpoint does not give back the saved weights")
    if module.teacher is not None and not module._teacher_is_ready():
        raise SystemExit("the EMA teacher of this checkpoint is not initialised (a warm-up checkpoint?)")
    teacher = sum(1 for k in back["state_dict"] if k.startswith("teacher."))
    print(f"{src.name} -> {out}  ({out.stat().st_size / 2**20:.1f} MB, {len(back['state_dict'])} tensors, "
          f"{teacher} of them the EMA teacher's; step {back.get('global_step')})")
    print(f"dataset {hp.get('dataset')}, label fraction {dm.get('label_fraction')}, draw {dm.get('draw')}")
    print(f"sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
