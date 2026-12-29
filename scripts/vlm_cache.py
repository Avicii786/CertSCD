"""Run SegEarth-OV (training-free open-vocabulary segmentation) on both dates of the training pairs
and cache its per-class probabilities.

    python scripts/vlm_cache.py --segearth-root ~/code/SegEarth-OV \
        --featup-ckpt ~/code/SegEarth-OV/simfeatup_dev/weights/xclip_jbu_one_million_aid.ckpt \
        --dataset second --root data/SECOND --out vlm_cache/second --all-train

Pairs: ``--all-train`` caches every training pair (needed for training). Without it, only the labeled
pairs of (draw, fraction) and a seeded subset of the unlabeled pool are cached, for the offline analysis
(``certscd.conformal.io.feasibility_ids``; scripts/feasibility_cp.py uses the same call, so both agree).

Per image: CLIP normalisation of the raw RGB image -> SegEarth-OV sliding-window logits over all
prompt queries -> softmax(logit_scale * logits) over the queries -> per class, the sum (default)
or max of its synonyms' probabilities -> (N, H, W), saved as uint8 (certscd.conformal.io).

--long-side L (default 0 = the image at its native size, as the caches of the paper were made):
the preprocessing of SegEarth-OV's own configs (configs/cfg_*.py: Resize scale=(448, 448),
keep_ratio=True), i.e. the image is resized (bilinear) so that its long side is L before the sliding
window, and the logits are resized back (bilinear) to the native size before the softmax, as the
SegEarth-OV / MMSegmentation pipeline does. Give such a cache its own --out.

The logits are taken from ``SegEarthSegmentation.predict`` by intercepting its
``postprocess_result`` call, so the script does not depend on the signature of the internal
sliding-window function. Existing cache files are skipped (resume) unless --overwrite.

MMSegmentation is NOT required. SegEarth-OV imports four OpenMMLab names (BaseSegmentor,
SegDataPreProcessor, PixelData, the MODELS registry) that play no role in the inference path
used here; when mmseg is not installed, minimal stand-ins are registered before the import.
The same is done for the unused BLIP and GEM backbones if their imports fail. If SimFeatUp's
compiled AdaptiveConv extension is not built, the pure-PyTorch version in
``certscd/teachers/adaptive_conv.py`` (same computation) is used instead.

Smoke run first:  ... --limit 2   (two pairs; prints the class shares of the first image).
"""

import argparse
import contextlib
import functools
import importlib
import json
import sys
import time
import types
from pathlib import Path

import torch
from _common import ROOT  # noqa: F401

from certscd.constants import get_dataset_spec
from certscd.conformal.io import cache_path, feasibility_ids, save_probs, write_meta
from certscd.data.datasets import build_dataset, has_official_val
from certscd.teachers.adaptive_conv import TorchAdaptiveConv

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def read_names(path: Path) -> tuple[list[str], list[int]]:
    """Queries and their class index, parsed like SegEarth-OV's name files."""
    queries, cls_of = [], []
    for c, line in enumerate(l.strip() for l in path.read_text().splitlines()):
        if not line:
            continue
        for word in line.split(","):
            queries.append(word.strip())
            cls_of.append(c)
    return queries, cls_of


@contextlib.contextmanager
def trusted_torch_load():
    """SegEarth-OV loads the SimFeatUp checkpoint with a bare torch.load; PyTorch >= 2.6 defaults
    to weights_only=True, which rejects Lightning-style checkpoints. The checkpoint is a trusted
    file passed with --featup-ckpt, so allow full unpickling while the model is built."""
    original = torch.load
    torch.load = functools.partial(original, weights_only=False)
    try:
        yield
    finally:
        torch.load = original


def _stub_module(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def install_openmmlab_stubs() -> bool:
    """Register minimal stand-ins for the OpenMMLab names segearth_segmentor.py imports, if
    mmseg is not installed. Returns True if stand-ins were installed."""
    try:
        import mmseg  # noqa: F401
        return False
    except ImportError:
        pass
    import torch.nn as nn

    class BaseSegmentor(nn.Module):               # only its constructor is used
        def __init__(self, data_preprocessor=None, init_cfg=None):
            super().__init__()
            self.data_preprocessor = data_preprocessor

    class SegDataPreProcessor(nn.Module):         # constructed, never called by predict()
        def __init__(self, **kwargs):
            super().__init__()
            self.cfg = kwargs

    class Registry:
        def register_module(self, *args, **kwargs):
            return lambda cls: cls

    class PixelData:                              # only used when data_samples are given
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    _stub_module("mmseg")
    _stub_module("mmseg.models")
    _stub_module("mmseg.models.segmentors", BaseSegmentor=BaseSegmentor)
    _stub_module("mmseg.models.data_preprocessor", SegDataPreProcessor=SegDataPreProcessor)
    _stub_module("mmseg.registry", MODELS=Registry())
    try:
        import mmengine.structures  # noqa: F401
    except ImportError:
        _stub_module("mmengine")
        _stub_module("mmengine.structures", PixelData=PixelData)
    return True


def install_unused_backbone_stubs() -> list[str]:
    """segearth_segmentor.py imports BLIP and GEM at module level; they are only used with
    clip_type='BLIP' / model_type='GEM'. If their imports fail (e.g. missing transformers),
    replace them by stand-ins that raise when called. Returns the stubbed names."""
    def unavailable(name):
        def fail(*args, **kwargs):
            raise RuntimeError(f"{name} backbone is not available in this environment")
        return fail

    stubbed = []
    try:
        importlib.import_module("BLIP.models.blip_retrieval")
    except Exception:
        _stub_module("BLIP")
        _stub_module("BLIP.models")
        _stub_module("BLIP.models.blip_retrieval", blip_retrieval=unavailable("BLIP"))
        stubbed.append("BLIP")
    try:
        importlib.import_module("gem")
    except Exception:
        _stub_module("gem", create_gem_model=unavailable("GEM"))
        stubbed.append("GEM")
    return stubbed


def build_teacher(args, name_path: Path):
    root = Path(args.segearth_root).expanduser().resolve()
    if not (root / "segearth_segmentor.py").is_file():
        raise SystemExit(f"--segearth-root: no segearth_segmentor.py in {root}")
    sys.path.insert(0, str(root))          # its bundled open_clip, prompts, simfeatup_dev, ...
    if install_openmmlab_stubs():
        print("mmseg not installed: using minimal stand-ins for its 4 imported names (not needed for inference)")
    stubbed = install_unused_backbone_stubs()
    if stubbed:
        print(f"unused backbones not importable, replaced by stand-ins: {', '.join(stubbed)}")
    from segearth_segmentor import SegEarthSegmentation   # noqa: E402
    with trusted_torch_load():
        model = SegEarthSegmentation(
            clip_type=args.clip_type, vit_type=args.vit_type, model_type="SegEarth",
            name_path=str(name_path), ignore_residual=True, feature_up=True,
            feature_up_cfg=dict(model_name="jbu_one", model_path=str(Path(args.featup_ckpt).expanduser())),
            cls_token_lambda=args.cls_token_lambda, prob_thd=0.0,
            slide_stride=args.slide_stride, slide_crop=args.slide_crop, logit_scale=args.logit_scale,
        )
    import simfeatup_dev.upsamplers as upsamplers   # noqa: E402
    if getattr(upsamplers, "AdaptiveConv", None) is None:
        upsamplers.AdaptiveConv = TorchAdaptiveConv
        print("SimFeatUp CUDA extension not built: using the pure-PyTorch adaptive convolution (same computation)")
    return model


TEACHER_KEYS = ("clip_type", "vit_type", "cls_token_lambda", "logit_scale", "slide_crop", "slide_stride",
                "long_side", "synonyms", "names", "dataset")


def settings_clash(meta_path: Path, new: dict) -> str:
    """'' if an existing cache (meta.json) was made with the same teacher settings as ``new`` (or there is
    none), else the differing settings. Caches made before --long-side existed are native (0)."""
    if not meta_path.is_file():
        return ""
    old = json.loads(meta_path.read_text())
    old.setdefault("long_side", 0)
    diff = [k for k in TEACHER_KEYS if k in old and old[k] != new[k]]
    if Path(str(old.get("featup_ckpt", new["featup_ckpt"]))).name != Path(str(new["featup_ckpt"])).name:
        diff.append("featup_ckpt")
    return ", ".join(f"{k}: {old.get(k)!r} -> {new.get(k)!r}" if k != "names" else "names: prompt file differs"
                     for k in diff)


def long_side_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """(h, w) after resizing so that the long side is long_side, keeping the aspect ratio (rounded as
    mmcv.rescale_size does for Resize(scale=(L, L), keep_ratio=True))."""
    s = long_side / max(h, w)
    return int(h * s + 0.5), int(w * s + 0.5)


@torch.no_grad()
def teacher_logits(model, x: torch.Tensor, long_side: int = 0) -> torch.Tensor:
    """(Q, H, W) logits at the native size of x (1, 3, H, W): x is resized to long_side first if > 0,
    and the logits are resized back."""
    h, w = x.shape[-2:]
    if long_side > 0 and (h, w) != long_side_size(h, w, long_side):
        x = torch.nn.functional.interpolate(x, size=long_side_size(h, w, long_side), mode="bilinear",
                                            align_corners=False)
    lg = query_logits(model, x)
    if lg.shape[-2:] != (h, w):
        lg = torch.nn.functional.interpolate(lg[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return lg


@torch.no_grad()
def query_logits(model, img: torch.Tensor) -> torch.Tensor:
    """(Q, H, W) raw logits of one image, intercepted from predict -> postprocess_result."""
    captured = {}

    def grab(seg_logits, *a, **k):
        captured["logits"] = seg_logits
        return seg_logits

    original = model.postprocess_result
    model.postprocess_result = grab
    try:
        model.predict(img, data_samples=None)
    finally:
        model.postprocess_result = original
    lg = captured["logits"]
    return (lg[0] if lg.dim() == 4 else lg).float()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segearth-root", required=True, help="clone of github.com/likyoo/SegEarth-OV")
    ap.add_argument("--featup-ckpt", required=True, help="SimFeatUp checkpoint xclip_jbu_one_million_aid.ckpt")
    ap.add_argument("--root", required=True, help="dataset root")
    ap.add_argument("--dataset", default="second", choices=["second", "jl1", "hiucd_mini"])
    ap.add_argument("--names", default=None, help="prompt file (default configs/vlm/<dataset>_names.txt)")
    ap.add_argument("--out", required=True, help="cache directory")
    ap.add_argument("--split-dir", default="splits")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1 / 16)
    ap.add_argument("--eval-set", default="unlabeled", choices=["unlabeled", "val"])
    ap.add_argument("--max-eval", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-train", action="store_true", help="cache every training pair instead")
    ap.add_argument("--split", default="train", choices=["train", "val"],
                    help="val: every pair of the dataset's own val/ folder (datasets that have one), for "
                         "scripts/alpha_probe.py; give it its own --out (ids may repeat across folders)")
    ap.add_argument("--clip-type", default="CLIP")
    ap.add_argument("--vit-type", default="ViT-B/16")
    ap.add_argument("--cls-token-lambda", type=float, default=-0.3, help="global bias alleviation (SegEarth-OV)")
    ap.add_argument("--logit-scale", type=float, default=50.0)
    ap.add_argument("--slide-crop", type=int, default=224)
    ap.add_argument("--slide-stride", type=int, default=112)
    ap.add_argument("--long-side", type=int, default=0,
                    help="resize each image so its long side is this before the teacher (SegEarth-OV's configs: "
                         "448); 0 = native size")
    ap.add_argument("--synonyms", default="sum", choices=["sum", "max"], help="class probability from its synonyms")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="process only the first N pairs (smoke run)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    spec = get_dataset_spec(args.dataset)
    name_path = Path(args.names or f"configs/vlm/{spec.name}_names.txt").resolve()
    queries, cls_of = read_names(name_path)
    n_cls = max(cls_of) + 1
    if n_cls != spec.num_lulc:
        raise SystemExit(f"{name_path} has {n_cls} classes, {spec.name} has {spec.num_lulc} "
                         f"({', '.join(spec.lulc_classes)})")
    print("class <- prompts:")
    for c, nm in enumerate(spec.lulc_classes):
        print(f"  {nm:>16} <- {', '.join(q for q, k in zip(queries, cls_of) if k == c)}")

    if args.split == "val":
        if not has_official_val(spec.name):
            raise SystemExit(f"--split val is for datasets with their own val/ folder; the validation pairs of "
                             f"{spec.name} are training pairs, cached by --all-train")
        ids = build_dataset(spec.name, args.root, split="val").ids
        print(f"pairs: all {len(ids)} pairs of the val/ folder")
    elif args.all_train:
        ids = build_dataset(spec.name, args.root, split="train").ids
    else:
        cal, ev = feasibility_ids(args.split_dir, spec.name, args.draw, args.fraction,
                                  args.eval_set, args.max_eval, args.seed)
        ids = cal + ev
        print(f"pairs: {len(cal)} calibration + {len(ev)} evaluation")
    if args.limit > 0:
        ids = ids[:args.limit]
        print(f"--limit {args.limit}: smoke run on {len(ids)} pairs")
    ds = build_dataset(spec.name, args.root, split=args.split, ids=ids, images_only=True)

    out = Path(args.out)
    new_meta = {"teacher": "SegEarth-OV", "clip_type": args.clip_type, "vit_type": args.vit_type,
                     "featup_ckpt": str(args.featup_ckpt), "cls_token_lambda": args.cls_token_lambda,
                     "logit_scale": args.logit_scale, "slide_crop": args.slide_crop,
                     "slide_stride": args.slide_stride, "long_side": args.long_side, "synonyms": args.synonyms,
                     "names": name_path.read_text(), "classes": list(spec.lulc_classes),
                     "dataset": spec.name, "split": args.split, "pairs": len(ids)}
    clash = settings_clash(out / "meta.json", new_meta)
    if clash:
        raise SystemExit(f"{out} holds a cache made with other teacher settings ({clash}); its files would be "
                         f"mixed with the new ones. Give this run its own --out.")
    write_meta(out, new_meta)
    model = build_teacher(args, name_path)
    model.eval()
    dev = torch.device(args.device)
    cls_idx = torch.tensor(cls_of, device=dev)
    mean = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)
    scale = float(getattr(model, "logit_scale", args.logit_scale))

    t0, done = time.time(), 0
    for k, sid in enumerate(ids):
        paths = [cache_path(out, sid, d) for d in (1, 2)]
        if not args.overwrite and all(p.is_file() for p in paths):
            continue
        imgs = ds._load_images(sid)
        for img_np, path in zip(imgs, paths):
            x = torch.from_numpy(img_np).to(dev).permute(2, 0, 1)[None].float() / 255.0
            x = (x - mean) / std
            lg = teacher_logits(model, x, args.long_side)
            if lg.shape[0] != len(queries):
                raise SystemExit(f"teacher returned {lg.shape[0]} query maps, prompt file has {len(queries)}")
            pq = torch.softmax(lg * scale, dim=0)                                  # (Q, H, W)
            pc = torch.zeros((n_cls, *pq.shape[1:]), device=dev)
            if args.synonyms == "sum":
                pc.index_add_(0, cls_idx, pq)
            else:
                for c in range(n_cls):
                    pc[c] = pq[cls_idx == c].max(0).values
            save_probs(path, pc.cpu().numpy())
            if done == 0 and path == paths[0]:      # sanity check on the first image
                share = torch.bincount(pc.argmax(0).flatten(), minlength=n_cls).float()
                share = (100 * share / share.sum()).tolist()
                print(f"first image ({sid}, t1) top-1 class shares: "
                      + ", ".join(f"{nm} {v:.1f}%" for nm, v in zip(spec.lulc_classes, share))
                      + f"; mean max probability {pc.max(0).values.mean().item():.3f}")
        done += 1
        if done % 50 == 0 or k == len(ids) - 1:
            el = time.time() - t0
            print(f"{k + 1}/{len(ids)} pairs, {el / max(done, 1):.2f} s/pair")
    print(f"cache: {out} ({json.loads((out / 'meta.json').read_text())['pairs']} pairs)")


if __name__ == "__main__":
    main()
