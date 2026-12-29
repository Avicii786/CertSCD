"""The method's pieces: merge rule, set-valued loss, certification maps through data and transforms."""

import random

import numpy as np
import pytest
import torch

from certscd.constants import IGNORE_INDEX as I, VLM_KEYS
from certscd.data.datasets import build_dataset
from certscd.data.transforms.geometric import SPATIAL_KEYS, BiTemporalGeometric
from certscd.losses import SCDCriterion, masked_ce
from certscd.pseudo import PseudoLabels, decode_bits, merge_certified
from synthetic import make_dataset

N = 6
FULL = (1 << N) - 1


def _row(values):
    return torch.tensor([values], dtype=torch.long).unsqueeze(0)     # (B=1, H=1, W=P)


def test_decode_bits():
    inf, single, cls = decode_bits(_row([0, 0b100, 0b101, FULL, I]), N)
    assert inf.view(-1).tolist() == [False, True, True, False, False]
    assert single.view(-1).tolist() == [False, True, False, False, False]
    assert cls.view(-1)[1].item() == 2


def test_merge_rule_table():
    # pixel:        0: teacher changed, class t1 known   1: teacher silent, certified
    #               2: teacher unchanged, certified (conflict)   3: unchanged, not certified
    #               4: silent, not certified             5: silent, certified, uninformative sets
    pl = PseudoLabels(change=_row([1, I, 0, 0, I, I]), sem1=_row([2, I, I, I, I, I]), sem2=_row([I] * 6))
    cert = _row([1, 1, 1, 0, 0, 1])
    bits1 = _row([0b011, 0b101, 0b001, 0, 0, FULL])
    bits2 = _row([0b100, 0b10000, 0b010, 0, 0, FULL])
    out, st = merge_certified(pl, cert, bits1, bits2, N)
    assert out.change.view(-1).tolist() == [1, 1, I, 0, I, 1]
    assert out.sem1.view(-1).tolist() == [2, I, I, I, I, I]          # teacher class kept; set target on pixel 1
    assert out.sem2.view(-1).tolist() == [2, 4, I, I, I, I]          # singleton sets become class labels
    assert out.bits1.view(-1).tolist() == [0, 0b101, 0, 0, 0, 0]
    assert out.bits2.view(-1).tolist() == [0] * 6
    assert st["vlm_added"].item() == pytest.approx(2 / 6) and st["vlm_conflict"].item() == pytest.approx(1 / 6)
    assert pl.change.view(-1).tolist() == [1, I, 0, 0, I, I]          # the input is not modified
    assert set(out.as_maps()) >= {"bits1", "bits2"}


def test_set_valued_loss_is_minus_log_of_set_mass():
    torch.manual_seed(0)
    logits = torch.randn(1, N, 1, 3, requires_grad=True)
    target = _row([2, I, I])
    bits = _row([0, 0b101, FULL])                                    # pixel 2: uninformative set, unused
    loss = masked_ce(logits, target, set_bits=bits)
    p = torch.softmax(logits.detach(), 1)[0, :, 0]
    expect = (-torch.log(p[2, 0]) - torch.log(p[0, 1] + p[2, 1])) / 2
    assert loss.item() == pytest.approx(expect.item(), rel=1e-5)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert masked_ce(logits.detach(), target).item() == pytest.approx(-torch.log(p[2, 0]).item(), rel=1e-5)


def test_criterion_uses_bit_targets():
    torch.manual_seed(1)
    logits = {k: torch.randn(1, c, 1, 3) for k, c in (("sem1", N), ("sem2", N), ("change", 2))}
    tgt = {"change": _row([1, 1, 0]), "sem1": _row([I, I, I]), "sem2": _row([1, I, I]),
           "bits1": _row([0b11, 0, 0]), "bits2": _row([0, 0, 0])}
    _, parts = SCDCriterion()(logits, tgt)
    p = torch.softmax(logits["sem1"], 1)[0, :, 0, 0]
    assert parts["sem1"].item() == pytest.approx(-torch.log(p[0] + p[1]).item(), rel=1e-5)


def test_geometric_transforms_move_the_maps_with_the_images():
    assert set(VLM_KEYS) <= set(SPATIAL_KEYS)
    random.seed(3)
    ch = torch.randint(0, 2, (8, 8))
    sample = {"img_t1": torch.randn(3, 8, 8), "img_t2": torch.randn(3, 8, 8), "change": ch.clone(),
              **{k: ch.clone() for k in VLM_KEYS}}
    out = BiTemporalGeometric(p_flip=1.0)(sample)
    for k in VLM_KEYS:
        assert torch.equal(out[k], out["change"])


def test_dataset_loads_the_maps(tmp_path):
    root = make_dataset(tmp_path / "SECOND", "second", n_train=4, n_val=2, n_test=2, size=32)
    ds = build_dataset("second", root, split="train", images_only=True)
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    for sid in ds.ids[:3]:
        np.save(maps_dir / f"{sid}.npy", np.stack([np.ones((32, 32), np.uint8), np.full((32, 32), 3, np.uint8),
                                                    np.full((32, 32), 4, np.uint8)]))
    ds.extra_maps_dir = maps_dir
    s = ds[0]
    assert s["vlm_cert"].dtype == torch.int64 and s["vlm_cert"].shape == (32, 32) and int(s["vlm_bits2"][0, 0]) == 4
    with pytest.raises(FileNotFoundError):
        ds[3]


def test_checks_veto_the_teachers_own_claims():
    # pixel 0: teacher changed, class 1 at t1 OUTSIDE the VLM set {0, 2} -> replaced by the set target
    # pixel 1: teacher changed, class 2 at t1 inside the set {2, 3} -> kept
    # pixel 2: teacher changed, VLM certifies no change (code 2) -> ignored
    # pixel 3: teacher changed, VLM set at t2 is the single class 4, teacher said 3 -> replaced by 4
    pl = PseudoLabels(change=_row([1, 1, 1, 1]), sem1=_row([1, 2, 0, I]), sem2=_row([I, I, 0, 3]))
    cert = _row([0, 0, 2, 0])
    bits1 = _row([0b00101, 0b01100, 0b00001, 0])
    bits2 = _row([0, 0, 0b00001, 0b10000])
    off, _ = merge_certified(pl, cert, bits1, bits2, N)
    assert off.change.view(-1).tolist() == [1, 1, 1, 1] and off.sem1.view(-1).tolist() == [1, 2, 0, I]
    on, st = merge_certified(pl, cert, bits1, bits2, N, class_check=True, nochange_veto=True)
    assert on.change.view(-1).tolist() == [1, 1, I, 1]
    assert on.sem1.view(-1).tolist() == [I, 2, I, I] and on.bits1.view(-1).tolist() == [0b00101, 0, 0, 0]
    assert on.sem2.view(-1).tolist() == [I, I, I, 4]
    assert st["vlm_nochange_veto"].item() == pytest.approx(1 / 4)
    assert st["vlm_class_veto"].item() == pytest.approx(2 / 4)
    assert st["_class_veto1"].view(-1).tolist() == [True, False, False, False]
    assert st["_teacher_sem1"].view(-1).tolist() == [1, 2, 0, I]     # the original teacher classes, for the monitor


def test_ablation_switches_remove_one_component_each():
    # pixel 0: teacher silent, certified, set {0,2}   pixel 1: teacher unchanged, certified (conflict)
    # pixel 2: teacher changed, no class at t1, set {3} (single)   pixel 3: teacher changed, set {1,4} at t1
    pl = PseudoLabels(change=_row([I, 0, 1, 1]), sem1=_row([I, I, I, I]), sem2=_row([I] * 4))
    cert = _row([1, 1, 0, 0])
    bits1 = _row([0b00101, 0b00001, 0b01000, 0b10010])
    bits2 = _row([0] * 4)
    full, _ = merge_certified(pl, cert, bits1, bits2, N)
    assert full.change.view(-1).tolist() == [1, I, 1, 1]
    assert full.sem1.view(-1).tolist() == [I, I, 3, I] and full.bits1.view(-1).tolist() == [0b00101, 0, 0, 0b10010]
    no_add, _ = merge_certified(pl, cert, bits1, bits2, N, add=False)
    assert no_add.change.view(-1).tolist() == [I, I, 1, 1]
    no_veto, _ = merge_certified(pl, cert, bits1, bits2, N, veto=False)
    assert no_veto.change.view(-1).tolist() == [1, 0, 1, 1]
    singles, _ = merge_certified(pl, cert, bits1, bits2, N, class_targets="singletons")
    assert singles.sem1.view(-1).tolist() == [I, I, 3, I] and singles.bits1.view(-1).tolist() == [0] * 4
    none, _ = merge_certified(pl, cert, bits1, bits2, N, class_targets="none")
    assert none.change.view(-1).tolist() == [1, I, 1, 1]
    assert none.sem1.view(-1).tolist() == [I] * 4 and none.bits1.view(-1).tolist() == [0] * 4
    with pytest.raises(ValueError):
        merge_certified(pl, cert, bits1, bits2, N, class_targets="all")
