"""Losses of the softmax baseline: masked CE, balanced change loss, SC loss, set targets,
the criterion and the target format."""

import pytest
import torch
import torch.nn.functional as F

from certscd.constants import IGNORE_INDEX
from certscd.losses import SCDCriterion, gt_targets, masked_ce, sc_loss
from certscd.losses.losses import balanced_mean


def test_masked_ce_and_all_ignored():
    logits = torch.randn(2, 6, 4, 4)
    t = torch.randint(0, 6, (2, 4, 4))
    t[1] = IGNORE_INDEX
    assert masked_ce(logits, t).item() == pytest.approx(
        F.cross_entropy(logits, t, ignore_index=IGNORE_INDEX).item(), rel=1e-6)
    z = masked_ce(logits, torch.full_like(t, IGNORE_INDEX))
    assert z.item() == 0.0 and not torch.isnan(z)


def test_sc_loss_matches_cosine_embedding_loss():
    p1 = torch.softmax(torch.randn(2, 6, 4, 4), 1)
    p2 = torch.softmax(torch.randn(2, 6, 4, 4), 1)
    ch = torch.randint(0, 2, (2, 4, 4))
    ref = torch.nn.CosineEmbeddingLoss(margin=0.0)(
        p1.permute(0, 2, 3, 1).reshape(-1, 6), p2.permute(0, 2, 3, 1).reshape(-1, 6),
        (1 - 2 * ch).reshape(-1).float())
    assert sc_loss(p1, p2, ch).item() == pytest.approx(ref.item(), rel=1e-5)


def test_gt_targets_format():
    l1 = torch.tensor([[0, 2, 255]])
    l2 = torch.tensor([[0, 5, 255]])
    ch = torch.tensor([[0, 1, 255]])
    t = gt_targets(l1, l2, ch, 6)
    assert t["change"].tolist() == [[0, 1, 255]]
    assert t["sem1"].tolist() == [[255, 1, 255]] and t["sem2"].tolist() == [[255, 4, 255]]


def test_criterion_backward_and_zero_valid():
    logits = {k: torch.randn(2, c, 8, 8, requires_grad=True) for k, c in (("sem1", 6), ("sem2", 6), ("change", 2))}
    tgt = {"change": torch.randint(0, 2, (2, 8, 8)), "sem1": torch.randint(0, 6, (2, 8, 8)),
           "sem2": torch.randint(0, 6, (2, 8, 8))}
    crit = SCDCriterion(sem_weight=0.5, lambda_sc=1.0, change_balance=(0.75, 0.25))
    loss, parts = crit(logits, tgt, step=100)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in parts.values())
    expect = 0.5 * (parts["sem1"] + parts["sem2"]) + parts["change"] + parts["sc"]
    assert loss.item() == pytest.approx(expect.item(), rel=1e-6)
    empty = {k: torch.full_like(v, IGNORE_INDEX) for k, v in tgt.items()}
    loss0, _ = crit({k: v.detach() for k, v in logits.items()}, empty, step=100)
    assert loss0.item() == 0.0


def test_balanced_change_loss_matches_bisrnet_weighting():
    """balance (0.75, 0.25) = 0.25 * mean over changed + 0.75 * mean over unchanged pixels."""
    torch.manual_seed(0)
    logits = torch.randn(2, 2, 6, 6, dtype=torch.float64)
    t = torch.randint(0, 2, (2, 6, 6))
    t[0, 0, :] = IGNORE_INDEX
    per = F.cross_entropy(logits, t, ignore_index=IGNORE_INDEX, reduction="none")
    ref = 0.25 * per[t == 1].mean() + 0.75 * per[t == 0].mean()
    assert masked_ce(logits, t, balance=(0.75, 0.25)).item() == pytest.approx(ref.item(), rel=1e-6)   # float32
    only_unchanged = torch.zeros_like(t)                 # an absent class contributes 0
    assert balanced_mean(per, only_unchanged, (0.75, 0.25)).item() == pytest.approx(0.75 * per.mean().item())
    with pytest.raises(ValueError):
        SCDCriterion(change_balance=[0.75, 0.25], change_class_weight=[1.0, 2.0])


def test_softmax_set_loss_is_minus_log_of_the_summed_probability():
    torch.manual_seed(3)
    logits = torch.randn(1, 4, 2, 2)
    t = torch.tensor([[[0, 1], [2, IGNORE_INDEX]]])
    st = torch.tensor([[[3, IGNORE_INDEX], [IGNORE_INDEX, IGNORE_INDEX]]])
    p = torch.softmax(logits, 1)[0]
    expect = torch.stack([-torch.log(p[0, 0, 0] + p[3, 0, 0]), -torch.log(p[1, 0, 1]), -torch.log(p[2, 1, 0])]).mean()
    assert masked_ce(logits, t, set_target=st).item() == pytest.approx(expect.item(), rel=1e-5)


def test_criterion_passes_set_targets():
    torch.manual_seed(5)
    logits = {k: torch.randn(1, c, 4, 4, requires_grad=True) for k, c in (("sem1", 6), ("sem2", 6), ("change", 2))}
    tgt = {"change": torch.ones(1, 4, 4, dtype=torch.long), "sem1": torch.randint(0, 6, (1, 4, 4)),
           "sem2": torch.randint(0, 6, (1, 4, 4))}
    tgt["set1"] = torch.where(torch.rand(1, 4, 4) < 0.5, (tgt["sem1"] + 1) % 6, torch.full((1, 4, 4), IGNORE_INDEX))
    tgt["set2"] = torch.full((1, 4, 4), IGNORE_INDEX)
    loss, parts = SCDCriterion()(logits, tgt)
    loss.backward()
    assert parts["sem1"].item() == pytest.approx(
        masked_ce(logits["sem1"].detach(), tgt["sem1"], set_target=tgt["set1"]).item(), rel=1e-5)


def test_pixel_weights_scale_each_pixel():
    torch.manual_seed(7)
    logits = torch.randn(1, 6, 4, 4)
    t = torch.randint(0, 6, (1, 4, 4))
    w = torch.rand(1, 4, 4)
    per = F.cross_entropy(logits, t, reduction="none")
    assert masked_ce(logits, t, pixel_weight=w).item() == pytest.approx((per * w).mean().item(), rel=1e-5)
