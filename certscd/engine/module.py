"""SCDModule: one LightningModule for supervised and semi-supervised training (baseline).

``semi: false`` -> labeled-only training (the lower bound).
``semi: true``  -> teacher-student weak-to-strong training:

    labeled pair   --A_w-->  student  -> L_s (GT targets)
    unlabeled pair --A_w-->  teacher (EMA, no grad) -> pseudo-label rule -> (change, sem1, sem2)
                   --A_s (per-date photometric, shared D4 + CutMix)--> student -> L_u
    loss = L_s + lambda_u * L_u ;  teacher <- ema_decay * teacher + (1 - ema_decay) * student

During the first ``ssl_warmup_steps`` only L_s is used; the teacher is then initialised as a
copy of the student.

UniMatch-style streams (configs/framework_configs/unimatch.yaml): ``n_strong`` independent
strong views of each unlabeled pair and one feature-perturbed view (the WEAK images through the
student with channel dropout ``fp_dropout`` on the encoder features, one mask per pair shared by
both dates, BatchNorm running statistics frozen during that pass), all trained on the SAME
teacher pseudo-labels:

    L_u = (1 - fp_weight) * mean_k L(strong_k) + fp_weight * L(fp)

UniMatch (Yang et al., CVPR 2023) uses n_strong = 2, fp_weight = 0.5, fp_dropout = 0.5;
n_strong = 1, fp_weight = 0 is the single-strong-view (FixMatch-style) pipeline.

``ema_teacher`` (labeled-only runs): keep the same EMA copy of the network as the semi runs
(initialised at ``ssl_warmup_steps``, decay ``ema_decay``) and select / report it, so that
labeled-only and semi-supervised runs are scored the same way.

Validation logs ``val_*`` for the student and ``val_teacher_*`` for the EMA teacher.
``val_select_sek`` is the SeK of the selected and reported model: the EMA teacher when it
exists and ``select_model: teacher``, the network otherwise. In semi runs it is -1e9 before the
teacher exists (the warm-up, when only the labeled loss runs and the method is not active yet), so
a semi-supervised result is never a warm-up checkpoint. Labeled-only runs are unchanged. An optional "monitor" loader
(analysis only) measures pseudo-label precision against held-back ground truth.

THE METHOD (``vlm_merge: true``, configs/main_configs/semi_vlm.yaml): the network teacher's
pseudo-labels are merged with the VLM teacher's certified changes, loaded per unlabeled pair from
``data.vlm_maps`` (scripts/certify_pairs.py): certscd/pseudo/merge.py. With maps written in
``--mode conformal`` this is the proposed model; with ``--mode pcc`` it is the raw-VLM control.
``vlm_class_check`` / ``vlm_nochange_veto`` (configs/main_configs/semi_vlm_checks.yaml) let the VLM
also check the teacher's own class labels and "changed" labels; the monitor then measures how often
each veto was right (monitor/vlm_class_veto_precision, monitor/vlm_nochange_veto_precision).

EXTENSION POINT for the method: ``_teacher_pseudo_labels(model, batch)`` receives the whole
unlabeled batch (images plus any extra per-pixel maps a dataset adds, e.g. precomputed
external-teacher maps moved by the same weak transform) and returns ``PseudoLabels``. Every
stream, loss and log below consumes only that object.
"""

import copy
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional, Tuple

import pytorch_lightning as pl
import torch

from certscd.constants import IGNORE_INDEX, get_dataset_spec
from certscd.data.transforms.strong_view import make_strong_view
from certscd.losses.criterion import SCDCriterion
from certscd.losses.targets import gt_targets
from certscd.metrics.scd_metrics import SCDMetrics
from certscd.models.network import SCDNet
from certscd.pseudo.labels import check_frame, inconsistent_mask
from certscd.pseudo.merge import CLASS_TARGETS, merge_certified
from certscd.pseudo.rules import check_rule, make_pseudo_labels, pseudo_label_stats


@contextmanager
def frozen_bn_running_stats(model: torch.nn.Module):
    """Inside the block, BatchNorm layers in train mode still normalise with batch statistics
    but leave running_mean / running_var unchanged (momentum 0); restored on exit."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    try:
        for m in bns:
            m.momentum = 0.0
        yield
    finally:
        for m, mom in zip(bns, saved):
            m.momentum = mom


def scd_maps(logits: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """SCD maps in label space: land-cover argmax (+1) where change is predicted, else 0."""
    changed = logits["change"].argmax(1) == 1
    s1 = logits["sem1"].argmax(1) + 1
    s2 = logits["sem2"].argmax(1) + 1
    return s1 * changed, s2 * changed


class SCDModule(pl.LightningModule):
    def __init__(
        self,
        dataset: str = "second",
        semi: bool = False,
        # ---- network ----
        backbone_weights: Optional[str] = "pretrained/resnet34.safetensors",
        decoder_channels: int = 128,
        output_stride: int = 32,         # 8: deep features at stride 8, as the Bi-SRNet / SCanNet encoders
        input_size: Optional[int] = None,  # e.g. 512: images resized inside the network; logits back at native size
        # ---- transition frame (consistency filter B2, pseudo-label statistics) ----
        frame: str = "general",
        # ---- losses ----
        sem_weight: float = 0.5,
        lambda_sc: float = 1.0,
        change_class_weight: Optional[List[float]] = None,
        change_balance: Optional[Tuple[float, float]] = (0.75, 0.25),
        # ---- optimisation (defaults = the Bi-SRNet / SCanNet recipe, see configs/base/trainer.yaml) ----
        optimizer: str = "sgd",
        lr: float = 0.1,
        encoder_lr_mult: float = 1.0,
        weight_decay: float = 5e-4,
        warmup_steps: int = 500,
        poly_power: float = 1.5,
        momentum: float = 0.9,
        nesterov: bool = True,
        # ---- semi-supervised ----
        rule: str = "softmax_perhead",
        tau: float = 0.95,
        lambda_u: float = 1.0,
        ema_decay: float = 0.99,
        ssl_warmup_steps: int = 2000,
        class_sets: bool = False,
        vlm_merge: bool = False,
        vlm_class_check: bool = False,
        vlm_nochange_veto: bool = False,
        vlm_add: bool = True,
        vlm_veto: bool = True,
        vlm_class_targets: str = "sets",
        n_strong: int = 1,
        fp_weight: float = 0.0,
        fp_dropout: float = 0.5,
        ema_teacher: bool = False,
        strong_strength: float = 0.4,
        strong_p_blur: float = 0.5,
        strong_p_photometric: float = 0.8,
        strong_geometric: bool = True,
        cutmix_p: float = 0.5,
        eval_teacher: bool = True,
        select_model: str = "teacher",
        # ---- evaluation ----
        test_use_teacher: bool = False,
        console_table: bool = True,
    ) -> None:
        super().__init__()
        check_frame(frame)
        if select_model not in ("teacher", "student"):
            raise ValueError("select_model must be 'teacher' or 'student'")
        if optimizer not in ("adamw", "sgd"):
            raise ValueError("optimizer must be 'adamw' or 'sgd'")
        if n_strong < 1:
            raise ValueError("n_strong must be >= 1")
        if not 0.0 <= fp_weight < 1.0:
            raise ValueError("fp_weight must be in [0, 1)")
        if fp_weight > 0 and not 0.0 < fp_dropout < 1.0:
            raise ValueError("fp_dropout must be in (0, 1) when fp_weight > 0")
        if semi:
            check_rule(rule)
        if (vlm_class_check or vlm_nochange_veto) and not vlm_merge:
            raise ValueError("vlm_class_check / vlm_nochange_veto need vlm_merge: true")
        if vlm_class_targets not in CLASS_TARGETS:
            raise ValueError(f"vlm_class_targets must be one of {CLASS_TARGETS}")
        self.save_hyperparameters()
        # Lightning's save_hyperparameters() skips an argument named "frame" unless LightningCLI
        # hands it the parsed config; store it so a module built directly has it too.
        self.hparams["frame"] = frame
        self.spec = get_dataset_spec(dataset)
        self.num_lulc = self.spec.num_lulc
        self.net = SCDNet(self.num_lulc, decoder_channels, backbone_weights, output_stride=output_stride,
                          input_size=input_size)
        self.criterion = SCDCriterion(sem_weight=sem_weight, lambda_sc=lambda_sc,
                                      change_class_weight=change_class_weight, change_balance=change_balance)
        self.teacher = None
        if semi or ema_teacher:
            self.teacher = copy.deepcopy(self.net)
            for p in self.teacher.parameters():
                p.requires_grad_(False)
            self.register_buffer("teacher_ready", torch.tensor(False))
        n_cls = self.spec.num_classes
        self.val_metrics = SCDMetrics(n_cls)
        self.val_teacher_metrics = SCDMetrics(n_cls)
        self.test_metrics = SCDMetrics(n_cls)
        self._monitor = None
        # console table (printed after every validation): running sums since the last one
        self._tr = {"steps": 0, "loss": 0.0, "ls": 0.0, "lu": 0.0, "lu_steps": 0}
        self._pseudo_sum: dict = {}
        self._pseudo_n = 0
        self._vlm_stats = None
        self._val_loss = [0.0, 0]
        self._skipped = 0
        self._round = 0

    # ------------------------------------------------------------------ basics

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> dict:
        return self.net(x1, x2)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()          # the teacher always predicts in eval mode
        return self

    def _gt(self, batch: dict) -> dict:
        return gt_targets(batch["label_t1"], batch["label_t2"], batch["change"], self.num_lulc)

    def _teacher_is_ready(self) -> bool:
        return self.teacher is not None and bool(self.teacher_ready.item())

    @torch.no_grad()
    def _init_teacher(self) -> None:
        self.teacher.load_state_dict(self.net.state_dict())
        self.teacher_ready.fill_(True)

    @torch.no_grad()
    def _ema_update(self) -> None:
        m = self.hparams.ema_decay
        for pt, ps in zip(self.teacher.parameters(), self.net.parameters()):
            pt.mul_(m).add_(ps.detach(), alpha=1 - m)
        for bt, bs in zip(self.teacher.buffers(), self.net.buffers()):
            if bt.dtype.is_floating_point:
                bt.mul_(m).add_(bs, alpha=1 - m)
            else:
                bt.copy_(bs)

    def _log_parts(self, prefix: str, parts: dict, batch_size: int) -> None:
        for k, v in parts.items():
            self.log(f"{prefix}/{k}", v.detach(), on_step=True, on_epoch=False, batch_size=batch_size)

    # ------------------------------------------------------------------ training

    def training_step(self, batch, batch_idx):
        self._parts = None
        if self.hparams.semi:
            loss = self._semi_step(batch["labeled"], batch["unlabeled"])
        else:
            loss = self._supervised_step(batch)
        parts = [loss.detach()] + (list(self._parts) if self._parts is not None else [])
        vals = torch.stack([v.float() for v in parts]).tolist()      # one GPU sync per step
        if not math.isfinite(vals[0]):
            # skip this update (like a skipped AMP step): no backward, no optimizer step
            self._skipped += 1
            return None
        self._tr["steps"] += 1
        self._tr["loss"] += vals[0]
        if len(vals) == 3:
            self._tr["ls"] += vals[1]
            self._tr["lu"] += vals[2]
            self._tr["lu_steps"] += 1
        return loss

    def _supervised_step(self, lab: dict) -> torch.Tensor:
        if (not self.hparams.semi and self.teacher is not None and not self._teacher_is_ready()
                and self.global_step >= self.hparams.ssl_warmup_steps):
            self._init_teacher()          # labeled-only + EMA: same start as the semi teacher
        bs = lab["img_t1"].shape[0]
        out = self.net(lab["img_t1"], lab["img_t2"])
        loss, parts = self.criterion(out, self._gt(lab), self.global_step)
        self.log("train/loss", loss.detach(), prog_bar=True, on_step=True, on_epoch=False, batch_size=bs)
        self._log_parts("train_s", parts, bs)
        return loss

    def _semi_step(self, lab: dict, unl: dict) -> torch.Tensor:
        hp = self.hparams
        step = self.global_step
        if step < hp.ssl_warmup_steps:
            return self._supervised_step(lab)
        if not self._teacher_is_ready():
            self._init_teacher()

        self.teacher.eval()             # never let BN/dropout of the teacher run in train mode
        with torch.no_grad():
            pl_, _ = self._teacher_pseudo_labels(self.teacher, unl)
        # n_strong independent strong views of the same pairs, each with the pseudo-label
        # maps moved consistently (own photometric draw, D4 transform and CutMix box)
        views = [make_strong_view(
            unl["img_t1"], unl["img_t2"], pl_.as_maps(), strength=hp.strong_strength,
            p_blur=hp.strong_p_blur, p_photometric=hp.strong_p_photometric,
            geometric=hp.strong_geometric, cutmix_p=hp.cutmix_p) for _ in range(hp.n_strong)]

        bl, bu = lab["img_t1"].shape[0], unl["img_t1"].shape[0]
        out = self.net(torch.cat([lab["img_t1"], *[v[0] for v in views]]),
                       torch.cat([lab["img_t2"], *[v[1] for v in views]]))
        out_l = {k: v[:bl] for k, v in out.items()}
        loss_s, parts_s = self.criterion(out_l, self._gt(lab), step)
        strong_losses, parts_u = [], None
        for i, (_, _, maps) in enumerate(views):
            lo = bl + i * bu
            loss_i, parts_i = self.criterion({k: v[lo:lo + bu] for k, v in out.items()}, maps, step,
                                             unlabeled=True)
            strong_losses.append(loss_i)
            parts_u = parts_i if parts_u is None else parts_u
        loss_u = strong_losses[0] if len(strong_losses) == 1 else torch.stack(strong_losses).mean()
        if hp.fp_weight > 0:
            # feature-perturbed WEAK view: same geometry as the teacher's input, so the
            # pseudo-label maps are used as they are. BatchNorm normalises this batch with its
            # own statistics but does not update the running statistics: those are used at
            # evaluation and copied into the teacher, and must describe clean features only
            with frozen_bn_running_stats(self.net):
                out_fp = self.net(unl["img_t1"], unl["img_t2"], feature_dropout=hp.fp_dropout)
            loss_fp, parts_fp = self.criterion(out_fp, pl_.as_maps(), step, unlabeled=True)
            loss_u = (1.0 - hp.fp_weight) * loss_u + hp.fp_weight * loss_fp
            self.log("train/loss_fp", loss_fp.detach(), on_step=True, on_epoch=False, batch_size=bu)
            self._log_parts("train_fp", parts_fp, bu)
        loss = loss_s + hp.lambda_u * loss_u
        self._parts = (loss_s.detach(), loss_u.detach())

        self.log("train/loss", loss.detach(), prog_bar=True, on_step=True, on_epoch=False, batch_size=bl)
        self.log("train/loss_u", loss_u.detach(), on_step=True, on_epoch=False, batch_size=bu)
        self._log_parts("train_s", parts_s, bl)
        self._log_parts("train_u", parts_u, bu)
        every = max(1, self.trainer.log_every_n_steps) if self._trainer is not None else 1
        if step % every == 0:
            stats = pseudo_label_stats(pl_, hp.frame)
            if hp.get("vlm_merge", False) and self._vlm_stats is not None:
                stats.update({k: float(v) for k, v in self._vlm_stats.items() if not k.startswith("_")})
            for k, v in stats.items():
                self.log(f"pseudo/{k}", v, on_step=True, on_epoch=False, batch_size=bu)
                self._pseudo_sum[k] = self._pseudo_sum.get(k, 0.0) + v
            self._pseudo_n += 1
        return loss

    @torch.no_grad()
    def _teacher_pseudo_labels(self, model, batch: dict):
        """Pseudo-labels for an unlabeled (weak-view) batch. Returns (PseudoLabels, scores).

        Baseline: the run's softmax rule (B1 / B2) on the teacher's prediction. This is the
        single extension point of the module (see the module docstring)."""
        hp = self.hparams
        out = model(batch["img_t1"], batch["img_t2"])
        pl_, scores = make_pseudo_labels(hp.rule, out, hp.tau, frame=hp.frame,
                                         class_sets=hp.get("class_sets", False))
        if hp.get("vlm_merge", False):
            if "vlm_cert" not in batch:
                raise RuntimeError("model.vlm_merge needs the certification maps: pass --data.vlm_maps "
                                   "<directory written by scripts/certify_pairs.py>")
            pl_, self._vlm_stats = merge_certified(pl_, batch["vlm_cert"], batch["vlm_bits1"],
                                                   batch["vlm_bits2"], self.num_lulc,
                                                   class_check=hp.get("vlm_class_check", False),
                                                   nochange_veto=hp.get("vlm_nochange_veto", False),
                                                   add=hp.get("vlm_add", True), veto=hp.get("vlm_veto", True),
                                                   class_targets=hp.get("vlm_class_targets", "sets"))
        return pl_, scores

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        if self._teacher_is_ready():
            self._ema_update()

    # ------------------------------------------------------------------ validation

    def on_validation_epoch_start(self) -> None:
        self._val_loss = [0.0, 0]
        self.val_metrics.reset()
        self.val_teacher_metrics.reset()
        self._monitor = None

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        if dataloader_idx == 0:
            out = self.net(batch["img_t1"], batch["img_t2"])
            vloss, _ = self.criterion(out, self._gt(batch), self.global_step)
            bs = batch["img_t1"].shape[0]
            self._val_loss[0] += float(vloss) * bs
            self._val_loss[1] += bs
            p1, p2 = scd_maps(out)
            self.val_metrics.update(p1, p2, batch["label_t1"], batch["label_t2"])
            if self.hparams.eval_teacher and self._teacher_is_ready():
                q1, q2 = scd_maps(self.teacher(batch["img_t1"], batch["img_t2"]))
                self.val_teacher_metrics.update(q1, q2, batch["label_t1"], batch["label_t2"])
        else:
            self._monitor_step(batch)

    @torch.no_grad()
    def _monitor_step(self, batch: dict) -> None:
        """Pseudo-label quality on held-back GT (analysis only, never a loss)."""
        hp = self.hparams
        if not hp.semi:
            return
        model = self.teacher if self._teacher_is_ready() else self.net
        pl_, _ = self._teacher_pseudo_labels(model, batch)
        gt = self._gt(batch)
        valid = gt["change"] != IGNORE_INDEX
        acc_c = (pl_.change != IGNORE_INDEX) & valid
        gt_changed = (gt["change"] == 1) & valid
        z = lambda: torch.zeros((), device=self.device)
        sem_ok, sem_n = z(), z()
        slots, slots_lab, sets_n, sets_ok, vbits_n, vbits_ok = z(), z(), z(), z(), z(), z()
        ncv_n, ncv_ok, clv_n, clv_ok = z(), z(), z(), z()
        vs = self._vlm_stats if hp.get("vlm_merge", False) else None
        if vs is not None:                        # were the VLM's vetoes right?
            ncv = vs["_nochange_veto"] & valid
            ncv_n, ncv_ok = ncv.sum(), (ncv & (gt["change"] == 0)).sum()   # vetoed "changed" truly unchanged
            for d, k in ((1, "sem1"), (2, "sem2")):
                clv = vs[f"_class_veto{d}"] & (gt[k] != IGNORE_INDEX)
                clv_n += clv.sum()
                clv_ok += (clv & (vs[f"_teacher_sem{d}"] != gt[k])).sum()   # vetoed class was wrong
        single = {k: pl_.single(d) for d, k in ((1, "sem1"), (2, "sem2"))}   # set labels -> ignore
        for d, k in ((1, "sem1"), (2, "sem2")):
            # single-class labels: the precision columns stay comparable with runs without sets
            a = (single[k] != IGNORE_INDEX) & (gt[k] != IGNORE_INDEX)
            sem_n += a.sum()
            sem_ok += (a & (single[k] == gt[k])).sum()
            # class slots of truly changed pixels: any label (single or set), and set labels
            slot = gt_changed & (gt[k] != IGNORE_INDEX)
            slots += slot.sum()
            slots_lab += (slot & (getattr(pl_, k) != IGNORE_INDEX)).sum()
            vb = getattr(pl_, f"bits{d}")
            if vb is not None:                            # VLM set-valued targets on truly changed pixels
                is_vb = slot & (vb > 0)
                vbits_n += is_vb.sum()
                vbits_ok += (is_vb & (((vb >> gt[k].clamp(min=0)) & 1) == 1)).sum()
            st = getattr(pl_, f"set{d}")
            if st is not None:
                is_set = slot & (st != IGNORE_INDEX)
                sets_n += is_set.sum()
                sets_ok += (is_set & ((getattr(pl_, k) == gt[k]) | (st == gt[k]))).sum()
        both = (single["sem1"] != IGNORE_INDEX) & (single["sem2"] != IGNORE_INDEX) & valid
        full = (pl_.change == 1) & both                      # full single-class "changed i -> j" triplets
        full_ok = full & gt_changed & (single["sem1"] == gt["sem1"]) & (single["sem2"] == gt["sem2"])
        any_full = (pl_.change != IGNORE_INDEX) & both
        bad = inconsistent_mask(pl_.change, single["sem1"], single["sem2"], hp.frame) & valid
        c = torch.stack([
            valid.sum(), acc_c.sum(), (acc_c & (pl_.change == gt["change"])).sum(),
            gt_changed.sum(), (gt_changed & (pl_.change == 1)).sum(), sem_n, sem_ok,
            full.sum(), full_ok.sum(), (full & (single["sem1"] == single["sem2"])).sum(),
            any_full.sum(), bad.sum(), slots, slots_lab, sets_n, sets_ok, vbits_n, vbits_ok,
            ncv_n, ncv_ok, clv_n, clv_ok,
        ]).double()
        self._monitor = c if self._monitor is None else self._monitor + c

    def on_validation_epoch_end(self) -> None:
        m = self.val_metrics.compute_and_reset()
        val_loss = self._val_loss[0] / max(self._val_loss[1], 1)
        for k, v in m.items():
            self.log(f"val_{k}", v, prog_bar=(k == "sek"), sync_dist=False)
        self.log("val_loss", val_loss)
        mt = None
        if self.teacher is not None:          # semi runs, and labeled-only runs with ema_teacher
            teacher_on = self._teacher_is_ready() and self.hparams.eval_teacher
            mt = self.val_teacher_metrics.compute_and_reset() if teacher_on else m
            for k, v in mt.items():
                self.log(f"val_teacher_{k}", v)
            if not teacher_on:
                mt = None   # nothing new to print before the teacher exists
        # the model whose validation SeK selects the checkpoint (and is reported): the EMA
        # teacher once it exists (select_model), else the student
        use_t = mt is not None and self.hparams.select_model == "teacher"
        select = (mt if use_t else m)["sek"]
        if self.hparams.semi and not self._teacher_is_ready():
            select = -1e9                     # warm-up: not a semi-supervised model yet
        self.log("val_select_sek", select)
        if self.hparams.console_table and self._trainer is not None and not self.trainer.sanity_checking:
            self._print_table(m, mt, val_loss)
        if self._monitor is not None:
            c = self._monitor.tolist()
            div = lambda a, b: a / b if b > 0 else 0.0
            self.log_dict({
                "monitor/coverage_change": div(c[1], c[0]),
                "monitor/precision_change": div(c[2], c[1]),
                "monitor/recall_changed": div(c[4], c[3]),
                "monitor/precision_semantic": div(c[6], c[5]),
                "monitor/precision_transition": div(c[8], c[7]),
                "monitor/same_class_change_rate": div(c[9], c[7]),
                "monitor/inconsistent_rate": div(c[11], c[10]),
                "monitor/class_coverage_changed": div(c[13], c[12]),
            })
            if self.hparams.get("class_sets", False):
                self.log_dict({"monitor/set_rate": div(c[14], c[12]),          # set labels / class slots
                               "monitor/set_precision": div(c[15], c[14])})    # true class inside the set
            if self.hparams.get("vlm_merge", False):
                self.log_dict({"monitor/vlm_set_rate": div(c[16], c[12]),      # VLM set targets / class slots
                               "monitor/vlm_set_precision": div(c[17], c[16])})  # true class inside the set
            if self.hparams.get("vlm_nochange_veto", False):
                self.log_dict({"monitor/vlm_nochange_veto_rate": div(c[18], c[0]),       # of monitored pixels
                               "monitor/vlm_nochange_veto_precision": div(c[19], c[18])})  # vetoed and unchanged
            if self.hparams.get("vlm_class_check", False):
                self.log_dict({"monitor/vlm_class_veto_rate": div(c[20], c[12]),         # of class slots
                               "monitor/vlm_class_veto_precision": div(c[21], c[20])})   # vetoed class was wrong
            self._monitor = None

    _COLS = (("Epoch", 5), ("Train-Loss", 10), ("Val-Loss", 8), ("SeK", 7), ("F1-SCD", 7), ("F1-BCD", 7),
             ("mIoU", 7), ("Score", 7), ("OA", 7), ("LR", 9))

    def on_fit_start(self) -> None:
        if self.hparams.get("vlm_nochange_veto", False):
            dm = getattr(self.trainer, "datamodule", None)
            maps = dm.hparams.get("vlm_maps") if dm is not None and hasattr(dm, "hparams") else None
            meta_f = Path(maps) / "meta.json" if maps else None
            if meta_f is None or not meta_f.is_file() or json.loads(meta_f.read_text()).get("lam_nc") is None:
                raise RuntimeError("model.vlm_nochange_veto needs certification maps with certified no-change: "
                                   "make them with scripts/certify_pairs.py --alpha-nc <level>")
        if self.hparams.console_table:
            iv, total = self.trainer.val_check_interval, int(self.trainer.estimated_stepping_batches)
            if isinstance(iv, int) and iv > 0:
                tail = f" + {total % iv} final updates" if total % iv else ""
                self.print(f"Console table: one 'Epoch' = {iv} optimizer updates, then one validation; "
                           f"{total // iv} epochs{tail} = {total} updates. Metrics in %, on the validation set.")

    def _table_epoch(self) -> int:
        iv = self.trainer.val_check_interval
        if isinstance(iv, int) and iv > 0:
            return max(0, int(round(self.global_step / iv)) - 1)
        return self._round

    def _print_table(self, m: dict, mt: Optional[dict], val_loss: float) -> None:
        """Printed after every validation, in the format:

        Epoch | Train-Loss | Val-Loss |     SeK |  F1-SCD |  F1-BCD |    mIoU |   Score |      OA |        LR
        -----------------------------------------------------------------------------------------------------
            0 |     1.0282 |   0.9667 |  9.1448 | 46.8641 | 57.9804 | 62.4702 | 25.1424 | 83.7901 |  1.43e-04
        Optimizer updates: 1000; skipped non-finite steps: 0

        Runs with an EMA teacher add an "EMA" row; semi runs add one pseudo-label line.
        """
        tr = self._tr
        train_loss = f"{tr['loss'] / tr['steps']:10.4f}" if tr["steps"] else f"{'-':>10}"
        lrs = [g["lr"] for g in self.trainer.optimizers[0].param_groups] if self.trainer.optimizers else [0.0]

        def metric_cells(x: dict) -> list[str]:
            return [f"{100 * x[k]:7.4f}" for k in ("sek", "fscd", "f1_bcd", "miou", "score", "oa")]

        head = " | ".join(f"{n:>{w}}" for n, w in self._COLS)
        lines = ["", head, "-" * len(head),
                 " | ".join([f"{self._table_epoch():>5}", train_loss, f"{val_loss:8.4f}", *metric_cells(m),
                             f"{max(lrs):9.2e}"])]
        if mt is not None:
            lines.append(" | ".join([f"{'EMA':>5}", f"{'':>10}", f"{'':>8}", *metric_cells(mt), f"{'':>9}"]))
        lines.append(f"Optimizer updates: {self.global_step}; skipped non-finite steps: {self._skipped}")
        if tr["lu_steps"]:
            line = f"L_s {tr['ls'] / tr['lu_steps']:.4f}; L_u {tr['lu'] / tr['lu_steps']:.4f}"
            if self._pseudo_n:
                a = {k: v / self._pseudo_n for k, v in self._pseudo_sum.items()}
                line += (f"; pseudo-labels: changed {100 * a['accept_changed']:.2f}%, "
                         f"unchanged {100 * a['accept_unchanged']:.2f}%, "
                         f"class t1 {100 * a['accept_sem1']:.2f}% / t2 {100 * a['accept_sem2']:.2f}%")
                if "accept_set1" in a:
                    line += f" (of which sets {100 * a['accept_set1']:.2f}% / {100 * a['accept_set2']:.2f}%)"
                if "vlm_added" in a:
                    line += (f"; VLM: changes added {100 * a['vlm_added']:.2f}%, conflicts ignored "
                             f"{100 * a['vlm_conflict']:.2f}%, set-valued class targets {100 * a['vlm_sets']:.2f}%")
                    if self.hparams.get("vlm_class_check", False):
                        line += f", teacher classes vetoed {100 * a['vlm_class_veto']:.2f}%"
                    if self.hparams.get("vlm_nochange_veto", False):
                        line += f", teacher 'changed' vetoed {100 * a['vlm_nochange_veto']:.2f}%"
            lines.append(line)
        self.print("\n".join(lines))
        self._round += 1
        self._tr = {"steps": 0, "loss": 0.0, "ls": 0.0, "lu": 0.0, "lu_steps": 0}
        self._pseudo_sum, self._pseudo_n = {}, 0

    # ------------------------------------------------------------------ test

    def on_test_epoch_start(self) -> None:
        self.test_metrics.reset()

    def test_step(self, batch, batch_idx):
        use_teacher = self.hparams.test_use_teacher and self._teacher_is_ready()
        model = self.teacher if use_teacher else self.net
        p1, p2 = scd_maps(model(batch["img_t1"], batch["img_t2"]))
        self.test_metrics.update(p1, p2, batch["label_t1"], batch["label_t2"])

    def on_test_epoch_end(self) -> None:
        m = self.test_metrics.compute_and_reset()
        for k, v in m.items():
            self.log(f"test_{k}", v)
        out_dir = Path(self.trainer.log_dir or self.trainer.default_root_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_used = "teacher" if (self.hparams.test_use_teacher and self._teacher_is_ready()) else "student"
        (out_dir / "test_metrics.json").write_text(json.dumps({**m, "model": model_used}, indent=2))

    # ------------------------------------------------------------------ optimiser

    def configure_optimizers(self):
        hp = self.hparams

        def split(params):
            decay, no_decay = [], []
            for p in params:
                if p.requires_grad:
                    (no_decay if p.ndim <= 1 else decay).append(p)
            return decay, no_decay

        enc_d, enc_n = split(self.net.encoder_parameters())
        dec_d, dec_n = split(self.net.decoder_parameters())
        lr_enc = hp.lr * hp.encoder_lr_mult
        groups = [
            {"params": enc_d, "lr": lr_enc, "weight_decay": hp.weight_decay},
            {"params": enc_n, "lr": lr_enc, "weight_decay": 0.0},
            {"params": dec_d, "lr": hp.lr, "weight_decay": hp.weight_decay},
            {"params": dec_n, "lr": hp.lr, "weight_decay": 0.0},
        ]
        groups = [g for g in groups if g["params"]]
        if hp.optimizer == "sgd":     # the Bi-SRNet / SCanNet recipe: SGD, Nesterov momentum
            opt = torch.optim.SGD(groups, lr=hp.lr, momentum=hp.momentum, nesterov=hp.nesterov)
        else:
            opt = torch.optim.AdamW(groups)
        total = int(self.trainer.estimated_stepping_batches)
        warm = min(hp.warmup_steps, max(total - 1, 0))

        def factor(step: int) -> float:
            if step < warm:
                return (step + 1) / warm
            frac = (step - warm) / max(1, total - warm)
            return max(0.0, 1.0 - frac) ** hp.poly_power

        sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


__all__ = ["SCDModule", "scd_maps", "frozen_bn_running_stats"]
