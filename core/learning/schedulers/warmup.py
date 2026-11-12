"""Learning-rate warmup scheduler for Agron."""

import copy
import math
from typing import Any

import torch


class WarmupScheduler:
    """Linearly increase learning rates before an optional scheduler.

    The optimizer starts at ``start_factor * base_lr`` and reaches the
    original learning rate after ``warmup_steps`` calls to ``step()``.

    After warmup, an optional PyTorch scheduler takes over. Without one,
    the learning rate remains at its original value.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        start_factor: float = 0.1,
        after_scheduler: Any | None = None,
    ) -> None:
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch Optimizer.")

        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
            raise TypeError("warmup_steps must be an integer.")

        if warmup_steps <= 0:
            raise ValueError("warmup_steps must be positive.")

        if isinstance(start_factor, bool) or not isinstance(
            start_factor, (int, float)
        ):
            raise TypeError("start_factor must be a number.")

        start_factor = float(start_factor)
        if not 0.0 < start_factor <= 1.0:
            raise ValueError("start_factor must be greater than 0 and at most 1.")

        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.start_factor = start_factor
        self.after_scheduler = after_scheduler

        self.base_lrs = []
        for group in optimizer.param_groups:
            try:
                base_lr = float(group["lr"])
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    "Optimizer base learning rates must be finite, "
                    "non-negative numbers."
                ) from None

            if not math.isfinite(base_lr) or base_lr < 0.0:
                raise ValueError(
                    "Optimizer base learning rates must be finite, "
                    "non-negative numbers."
                )

            self.base_lrs.append(base_lr)

        self.last_epoch = 0
        self.finished = False

        self._set_lrs(
            [base_lr * self.start_factor for base_lr in self.base_lrs]
        )

    def _set_lrs(self, learning_rates: list[float]) -> None:
        if len(learning_rates) != len(self.optimizer.param_groups):
            raise ValueError(
                "Learning-rate count must match optimizer parameter groups."
            )

        for group, learning_rate in zip(
            self.optimizer.param_groups, learning_rates
        ):
            group["lr"] = learning_rate

        self._last_lr = list(learning_rates)

    def get_last_lr(self) -> list[float]:
        """Return the most recently applied learning rates."""
        return list(self._last_lr)

    def step(self, metrics: float | None = None) -> None:
        """Advance warmup or the scheduler that follows it."""

        if not self.finished:
            self.last_epoch += 1
            progress = min(self.last_epoch / self.warmup_steps, 1.0)
            factor = self.start_factor + (
                1.0 - self.start_factor
            ) * progress

            self._set_lrs(
                [base_lr * factor for base_lr in self.base_lrs]
            )

            if self.last_epoch >= self.warmup_steps:
                self.finished = True

            return

        if self.after_scheduler is not None:
            if isinstance(
                self.after_scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau,
            ):
                if metrics is None:
                    raise ValueError(
                        "metrics must be provided after warmup when using "
                        "ReduceLROnPlateau."
                    )
                self.after_scheduler.step(metrics)
            else:
                if metrics is not None:
                    raise ValueError(
                        "metrics are only supported by ReduceLROnPlateau."
                    )
                self.after_scheduler.step()

            self._last_lr = [
                float(group["lr"])
                for group in self.optimizer.param_groups
            ]
        else:
            self._set_lrs(self.base_lrs)

        self.last_epoch += 1

    def state_dict(self) -> dict[str, Any]:
        """Return state required to resume warmup and scheduling."""
        return {
            "warmup_steps": self.warmup_steps,
            "start_factor": self.start_factor,
            "base_lrs": list(self.base_lrs),
            "last_epoch": self.last_epoch,
            "finished": self.finished,
            "last_lr": self.get_last_lr(),
            "after_scheduler": (
                self.after_scheduler.state_dict()
                if self.after_scheduler is not None
                else None
            ),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore warmup and underlying scheduler state."""
        if not isinstance(state_dict, dict):
            raise TypeError("state_dict must be a dictionary.")

        if state_dict.get("warmup_steps") != self.warmup_steps:
            raise ValueError("Saved warmup_steps does not match configuration.")

        if state_dict.get("start_factor") != self.start_factor:
            raise ValueError("Saved start_factor does not match configuration.")

        saved_base_lrs = state_dict.get("base_lrs")
        if (
            not isinstance(saved_base_lrs, (list, tuple))
            or len(saved_base_lrs) != len(self.optimizer.param_groups)
        ):
            raise ValueError("Saved base learning rates do not match optimizer.")

        try:
            validated_base_lrs = []
            for value in saved_base_lrs:
                if isinstance(value, bool):
                    raise ValueError
                numeric_value = float(value)
                if not math.isfinite(numeric_value):
                    raise ValueError
                validated_base_lrs.append(numeric_value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Saved base learning rates must be finite numbers."
            ) from None

        saved_epoch = state_dict.get("last_epoch")
        if isinstance(saved_epoch, bool) or not isinstance(saved_epoch, int):
            raise ValueError("Saved last_epoch must be an integer.")
        if saved_epoch < 0:
            raise ValueError("Saved last_epoch cannot be negative.")

        saved_finished = state_dict.get("finished")
        if not isinstance(saved_finished, bool):
            raise ValueError("Saved finished state must be a boolean.")

        if saved_finished != (saved_epoch >= self.warmup_steps):
            raise ValueError(
                "Saved finished state is inconsistent with last_epoch."
            )

        saved_last_lr = state_dict.get("last_lr")
        if (
            not isinstance(saved_last_lr, (list, tuple))
            or len(saved_last_lr) != len(self.optimizer.param_groups)
        ):
            raise ValueError("Saved learning rates do not match optimizer.")

        try:
            validated_last_lrs = []
            for value in saved_last_lr:
                if isinstance(value, bool):
                    raise ValueError
                numeric_value = float(value)
                if not math.isfinite(numeric_value):
                    raise ValueError
                validated_last_lrs.append(numeric_value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Saved learning rates must be finite numbers."
            ) from None

        saved_after_state = state_dict.get("after_scheduler")
        if self.after_scheduler is None:
            if saved_after_state is not None:
                raise ValueError("Saved state contains an unexpected scheduler.")
        else:
            if saved_after_state is None:
                raise ValueError("Saved state is missing the underlying scheduler.")
            previous_after_state = copy.deepcopy(
                self.after_scheduler.state_dict()
            )
            try:
                self.after_scheduler.load_state_dict(saved_after_state)
            except Exception as load_error:
                try:
                    self.after_scheduler.load_state_dict(previous_after_state)
                except Exception as rollback_error:
                    raise RuntimeError(
                        "Scheduler state loading failed, and restoring the "
                        "previous scheduler state also failed."
                    ) from rollback_error
                raise load_error

        self.base_lrs = validated_base_lrs
        self.last_epoch = saved_epoch
        self.finished = saved_finished
        self._set_lrs(validated_last_lrs)

