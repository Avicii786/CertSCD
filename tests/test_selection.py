"""Baseline pseudo-label rules (B1 per-head softmax, B2 consistency filter, two-class sets)."""

import pytest
import torch

from certscd.constants import IGNORE_INDEX
from certscd.pseudo import (FRAMES, inconsistent_mask, make_pseudo_labels, pseudo_label_stats,
                             select_pseudo_labels)
from certscd.pseudo.rules import RuleScores, check_rule

I = IGNORE_INDEX


def _scores(changed, from_, to):
    """One row of pixels: changed (P,), class scores (P, N) per date -> RuleScores (B=1, H=1)."""
    ch = torch.tensor(changed, dtype=torch.float32).view(1, 1, -1)
    f = torch.tensor(from_, dtype=torch.float32).t().unsqueeze(0).unsqueeze(2)   # (1, N, 1, P)
    t = torch.tensor(to, dtype=torch.float32).t().unsqueeze(0).unsqueeze(2)
    return RuleScores(changed=ch, unchanged=1 - ch, from_=f, to=t)


def test_b1_thresholds_each_head_and_labels_classes_only_on_changed():
    s = _scores([0.97, 0.97, 0.02, 0.60],
                [[0.96, 0.02, 0.02], [0.50, 0.40, 0.10], [0.98, 0.01, 0.01], [0.98, 0.01, 0.01]],
                [[0.01, 0.98, 0.01], [0.01, 0.01, 0.98], [0.98, 0.01, 0.01], [0.01, 0.98, 0.01]])
    pl = select_pseudo_labels(s, 0.95)
    assert pl.change.view(-1).tolist() == [1, 1, 0, I]           # last: neither status reaches tau
    assert pl.sem1.view(-1).tolist() == [0, I, I, I]              # classes only on accepted-changed pixels
    assert pl.sem2.view(-1).tolist() == [1, 2, I, I]
    assert pl.set1 is None and pl.set2 is None


def test_class_sets_add_the_second_class_where_the_pair_reaches_tau():
    s = _scores([0.97, 0.97], [[0.50, 0.46, 0.04], [0.50, 0.30, 0.20]], [[0.98, 0.01, 0.01]] * 2)
    pl = select_pseudo_labels(s, 0.95, class_sets=True)
    assert pl.sem1.view(-1).tolist() == [0, I] and pl.set1.view(-1).tolist() == [1, I]
    assert pl.single(1).view(-1).tolist() == [I, I]               # set labels are not single labels
    assert pl.set2.view(-1).tolist() == [I, I]


@pytest.mark.parametrize("frame", FRAMES)
def test_b2_drops_impossible_triplets(frame):
    # pixel 0: unchanged with confidently different classes -> impossible in both frames
    # pixel 1: changed with the same class -> impossible in the strict frame only
    s = _scores([0.01, 0.99], [[0.98, 0.01, 0.01], [0.98, 0.01, 0.01]], [[0.01, 0.98, 0.01], [0.98, 0.01, 0.01]])
    keep = select_pseudo_labels(s, 0.95)
    assert keep.change.view(-1).tolist() == [0, 1]
    drop = select_pseudo_labels(s, 0.95, drop_inconsistent=True, frame=frame)
    expect = [I, 1] if frame == "general" else [I, I]
    assert drop.change.view(-1).tolist() == expect


def test_inconsistent_mask_frames():
    ch = torch.tensor([[0, 0, 1, 1]])
    s1 = torch.tensor([[1, 1, 2, 2]])
    s2 = torch.tensor([[2, 1, 2, I]])
    assert inconsistent_mask(ch, s1, s2, "general").tolist() == [[True, False, False, False]]
    assert inconsistent_mask(ch, s1, s2, "strict").tolist() == [[True, False, True, False]]
    with pytest.raises(ValueError):
        inconsistent_mask(ch, s1, s2, "nope")


def test_make_pseudo_labels_from_logits_and_stats():
    torch.manual_seed(0)
    logits = {"sem1": torch.randn(2, 6, 8, 8) * 5, "sem2": torch.randn(2, 6, 8, 8) * 5,
              "change": torch.randn(2, 2, 8, 8) * 5}
    pl, sc = make_pseudo_labels("softmax_perhead", logits, 0.9)
    assert pl.change.shape == (2, 8, 8) and sc.from_.shape == (2, 6, 8, 8)
    assert bool(((pl.sem1 != I) <= (pl.change == 1)).all())        # classes only where changed
    st = pseudo_label_stats(pl)
    assert 0.0 <= st["accept_changed"] <= 1.0 and st["inconsistent_of_full"] >= 0.0
    with pytest.raises(ValueError):
        check_rule("unknown_rule")
