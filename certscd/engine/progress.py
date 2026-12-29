"""Progress bar whose "epoch" is one block of ``val_check_interval`` optimizer updates.

The console table printed by SCDModule after every validation calls such a block an
"Epoch" (one validation every 1,000 updates on SECOND). Lightning's default bar counts
data epochs instead (41 steps at 1/8 labeled-only, 292 in semi mode), so the two would
not match. This bar shows, per block:

    Epoch 3: 100%|██████████| 1000/1000 [07:12<00:00, 2.31it/s, loss=0.8123, run ETA=1:05:40]

It stays on screen when the block ends, so the time each epoch took is visible above its
table. A short validation bar is shown while validating (and then removed).
"""

from __future__ import annotations

import sys
import time
from datetime import timedelta
from typing import Any, Optional

from pytorch_lightning.callbacks.progress.progress_bar import ProgressBar
from tqdm import tqdm


class UpdateBlockProgressBar(ProgressBar):
    def __init__(self, refresh_rate: int = 10) -> None:
        super().__init__()
        self.refresh_rate = max(1, int(refresh_rate))
        self._enabled = True
        self._train_bar: Optional[tqdm] = None
        self._eval_bar: Optional[tqdm] = None
        self._block_start = 0
        self._start_step = 0
        self._t0: Optional[float] = None

    # ---------------------------------------------------------------- ProgressBar API
    def disable(self) -> None:
        self._enabled = False

    def enable(self) -> None:
        self._enabled = True

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def is_disabled(self) -> bool:
        return not self._enabled

    def print(self, *args: Any, sep: str = " ", **kwargs: Any) -> None:
        msg = sep.join(map(str, args))
        if self._train_bar is not None or self._eval_bar is not None:
            tqdm.write(msg, file=sys.stdout)
        else:
            print(msg, **kwargs)

    # ---------------------------------------------------------------- helpers
    def _interval(self, trainer) -> Optional[int]:
        iv = trainer.val_check_interval
        return iv if isinstance(iv, int) and iv > 0 else None

    def _max_updates(self, trainer) -> int:
        return int(trainer.estimated_stepping_batches)

    def _open_train_bar(self, trainer) -> None:
        iv = self._interval(trainer)
        step, total = trainer.global_step, self._max_updates(trainer)
        if iv is None:      # fall back to data epochs
            self._block_start, length, k = step, int(self.total_train_batches), trainer.current_epoch
        else:
            k = step // iv
            self._block_start = k * iv
            length = min(iv, total - self._block_start)
        self._train_bar = tqdm(total=length, initial=step - self._block_start, desc=f"Epoch {k}",
                               file=sys.stdout, leave=True, dynamic_ncols=True, smoothing=0.05)

    def _close_train_bar(self) -> None:
        if self._train_bar is not None:
            self._train_bar.close()
            self._train_bar = None

    # ---------------------------------------------------------------- training
    def on_train_start(self, trainer, pl_module) -> None:
        self._t0 = time.time()
        self._start_step = trainer.global_step

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        if self._enabled and self._train_bar is None:
            self._open_train_bar(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        bar = self._train_bar
        if bar is None:
            return
        done = trainer.global_step - self._block_start
        block_end = done >= bar.total
        if block_end or batch_idx % self.refresh_rate == 0:
            bar.n = min(done, bar.total)
            post = {}
            loss = trainer.progress_bar_metrics.get("train/loss")
            if loss is not None:
                post["loss"] = f"{float(loss):.4f}"
            steps_done = trainer.global_step - self._start_step
            if steps_done > 0 and self._t0 is not None:
                per = (time.time() - self._t0) / steps_done
                left = max(self._max_updates(trainer) - trainer.global_step, 0)
                post["run ETA"] = str(timedelta(seconds=int(per * left)))
            bar.set_postfix(post, refresh=False)
            bar.refresh()
        if block_end:
            self._close_train_bar()          # the next batch opens the next block

    def on_train_end(self, trainer, pl_module) -> None:
        self._close_train_bar()
        took = timedelta(seconds=int(time.time() - self._t0)) if self._t0 else "?"
        msg = f"Training finished: {trainer.global_step} optimizer updates in {took}."
        ck = trainer.checkpoint_callback
        if ck is not None and getattr(ck, "best_model_score", None) is not None:
            msg += f" Best {ck.monitor} = {100 * float(ck.best_model_score):.4f} -> {ck.best_model_path}"
        self.print(msg)

    # ---------------------------------------------------------------- evaluation
    def _open_eval_bar(self, trainer, desc: str, total) -> None:
        if not self._enabled:
            return
        total = int(total) if total not in (None, float("inf")) else None
        self._eval_bar = tqdm(total=total, desc=desc, file=sys.stdout, leave=False, dynamic_ncols=True)

    def _close_eval_bar(self) -> None:
        if self._eval_bar is not None:
            self._eval_bar.close()
            self._eval_bar = None

    def on_validation_start(self, trainer, pl_module) -> None:
        if not trainer.sanity_checking:
            self._open_eval_bar(trainer, "Validation", self.total_val_batches)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        if self._eval_bar is not None:
            self._eval_bar.update(1)

    def on_validation_end(self, trainer, pl_module) -> None:
        self._close_eval_bar()

    def on_test_start(self, trainer, pl_module) -> None:
        self._open_eval_bar(trainer, "Test", sum(trainer.num_test_batches))

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        if self._eval_bar is not None:
            self._eval_bar.update(1)

    def on_test_end(self, trainer, pl_module) -> None:
        self._close_eval_bar()


__all__ = ["UpdateBlockProgressBar"]
