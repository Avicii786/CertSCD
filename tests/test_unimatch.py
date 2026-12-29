"""UniMatch-style streams (two strong views + feature perturbation) and the labeled-only EMA control."""

import pytest
import torch

from certscd.engine.module import SCDModule, frozen_bn_running_stats
from certscd.pseudo.rules import make_pseudo_labels
from certscd.models import SCDNet
from certscd.models.network import shared_channel_dropout


def _batch(n=2, size=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    lab_t1 = torch.randint(1, 7, (n, size, size), generator=g)
    lab_t2 = torch.randint(1, 7, (n, size, size), generator=g)
    change = torch.randint(0, 2, (n, size, size), generator=g)
    lab = {"img_t1": torch.randn(n, 3, size, size, generator=g), "img_t2": torch.randn(n, 3, size, size, generator=g),
           "label_t1": lab_t1 * change, "label_t2": lab_t2 * change, "change": change}
    unl = {"img_t1": torch.randn(n, 3, size, size, generator=g), "img_t2": torch.randn(n, 3, size, size, generator=g)}
    return {"labeled": lab, "unlabeled": unl}


def _module(**kw):
    args = dict(dataset="second", semi=True, rule="softmax_perhead", tau=0.0,
                backbone_weights=None, ssl_warmup_steps=0, console_table=False)
    args.update(kw)
    m = SCDModule(**args)
    m.log = lambda *a, **k: None          # no trainer attached
    return m


class Recorder:
    """Wraps the criterion and remembers every call (targets and returned loss)."""

    def __init__(self, crit):
        self.crit, self.calls = crit, []

    def __call__(self, logits, targets, step=0, **kw):
        loss, parts = self.crit(logits, targets, step, **kw)
        self.calls.append({"loss": loss.detach(), "targets": {k: v.clone() for k, v in targets.items()}})
        return loss, parts


def test_feature_dropout_changes_output_and_zero_is_identity():
    torch.manual_seed(0)
    net = SCDNet(6).eval()
    x1, x2 = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    a, b = net(x1, x2), net(x1, x2, feature_dropout=0.0)
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = net(x1, x2, feature_dropout=0.5)                      # applied even in eval mode
    assert not torch.allclose(a["change"], c["change"])
    assert c["sem1"].shape == a["sem1"].shape and c["change"].shape == a["change"].shape


def test_feature_dropout_mask_is_shared_by_both_dates():
    """Identical dates stay identical under the perturbation: no fake change is created."""
    torch.manual_seed(3)
    net = SCDNet(6).train()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = net(x, x.clone(), feature_dropout=0.5)
        clean = net(x, x.clone())
    assert torch.equal(out["sem1"], out["sem2"])
    assert not torch.allclose(out["sem1"], clean["sem1"])
    t = torch.randn(6, 8, 4, 4)                                  # 3 pairs: rows 0-2 date 1, 3-5 date 2
    d = shared_channel_dropout(t, 3, 0.5)
    zero1, zero2 = d[:3].abs().sum((2, 3)) == 0, d[3:].abs().sum((2, 3)) == 0
    assert torch.equal(zero1, zero2) and zero1.any() and (~zero1).any()
    kept = ~zero1
    assert torch.allclose(d[:3][kept], 2 * t[:3][kept]) and torch.allclose(d[3:][kept], 2 * t[3:][kept])


def test_frozen_bn_running_stats():
    net = SCDNet(6).train()
    bn = net.decoder.lateral[0][1]
    before = (bn.running_mean.clone(), bn.running_var.clone(), bn.momentum)
    with frozen_bn_running_stats(net):
        net(torch.randn(2, 3, 32, 32) * 5 + 3, torch.randn(2, 3, 32, 32), feature_dropout=0.5)
    assert torch.equal(bn.running_mean, before[0]) and torch.equal(bn.running_var, before[1])
    assert bn.momentum == before[2]
    net(torch.randn(2, 3, 32, 32) * 5 + 3, torch.randn(2, 3, 32, 32))          # outside: updates again
    assert not torch.equal(bn.running_mean, before[0])


@pytest.mark.parametrize("rule", ["softmax_perhead", "softmax_consistency"])
def test_unimatch_loss_is_weighted_mean_of_streams(rule):
    torch.manual_seed(1)
    m = _module(rule=rule, n_strong=2, fp_weight=0.5, fp_dropout=0.5, lambda_u=2.0)
    m._init_teacher()
    rec = Recorder(m.criterion)
    m.criterion = rec
    seen = []
    forward = m.net.forward
    bn = m.net.decoder.lateral[0][1]

    def spy(x1, x2, feature_dropout=0.0):
        before = bn.running_mean.clone()
        out = forward(x1, x2, feature_dropout)
        seen.append((x1.shape[0], feature_dropout, torch.equal(before, bn.running_mean)))
        return out

    m.net.forward = spy
    batch = _batch()
    loss = m._semi_step(batch["labeled"], batch["unlabeled"])
    # one forward on [labeled, strong 1, strong 2] without dropout (BN statistics updated), one on
    # the weak view with dropout (BN running statistics left untouched)
    assert seen == [(6, 0.0, False), (2, 0.5, True)]
    assert len(rec.calls) == 4                                 # labeled, strong 1, strong 2, fp
    l_s, l1, l2, l_fp = (c["loss"] for c in rec.calls)
    expect = l_s + 2.0 * (0.5 * (l1 + l2) / 2 + 0.5 * l_fp)
    assert torch.allclose(loss.detach(), expect, rtol=1e-5, atol=1e-6)
    # the feature-perturbed stream is trained on the teacher's pseudo-labels as they are (weak geometry)
    with torch.no_grad():
        pl, _ = make_pseudo_labels(rule, m.teacher(batch["unlabeled"]["img_t1"], batch["unlabeled"]["img_t2"]),
                                   m.hparams.tau)
    assert all(torch.equal(rec.calls[3]["targets"][k], v) for k, v in pl.as_maps().items())
    loss.backward()
    assert m.net.encoder.layer1[0].conv1.weight.grad is not None


def test_single_strong_view_pipeline_is_unchanged():
    torch.manual_seed(2)
    m = _module(n_strong=1, fp_weight=0.0, lambda_u=1.0)
    m._init_teacher()
    rec = Recorder(m.criterion)
    m.criterion = rec
    batch = _batch()
    loss = m._semi_step(batch["labeled"], batch["unlabeled"])
    assert len(rec.calls) == 2
    assert torch.allclose(loss.detach(), rec.calls[0]["loss"] + rec.calls[1]["loss"])


def test_bad_stream_settings_are_rejected():
    for kw in ({"n_strong": 0}, {"fp_weight": 1.0}, {"fp_weight": 0.5, "fp_dropout": 0.0}):
        with pytest.raises(ValueError):
            _module(**kw)


def test_labeled_only_ema_teacher_starts_at_warmup_and_tracks_the_network():
    m = _module(semi=False, ema_teacher=True, ssl_warmup_steps=0)
    assert m.teacher is not None and not m._teacher_is_ready()
    batch = _batch()
    m._supervised_step(batch["labeled"])                       # step 0 >= warm-up: initialised
    assert m._teacher_is_ready()
    assert all(torch.equal(a, b) for a, b in zip(m.teacher.parameters(), m.net.parameters()))
    with torch.no_grad():
        for p in m.net.parameters():
            p.add_(1.0)
    m.on_train_batch_end(None, batch, 0)                       # EMA update, decay 0.99
    p_t, p_s = next(m.teacher.parameters()), next(m.net.parameters())
    assert torch.allclose(p_t, p_s - 0.99, atol=1e-5)
    assert _module(semi=False).teacher is None                 # default labeled-only: no teacher
