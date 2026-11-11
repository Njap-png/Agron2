"""Learning-rate scheduler implementations for Agron."""

import math
from typing import Any

import torch


class LearningRateSchedulerAlgorithm:
    """Build validated PyTorch learning-rate schedulers.

    Supported scheduler names:
        - step
        - exponential
        - cosine
        - plateau

    The returned PyTorch scheduler is controlled by the training loop.
    For plateau scheduling, call scheduler.step(validation_metric).
    """

    SUPPORTED_SCHEDULERS = (
        "step",
        "exponential",
        "cosine",
        "plateau",
    )

    def build(
        self,
        optimizer: torch.optim.Optimizer,
        config: Any,
    ) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau:
        """Build a scheduler for an existing PyTorch optimizer."""

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch Optimizer.")

        scheduler_name = self._get(config, "scheduler", "step")

        if not isinstance(scheduler_name, str):
            raise TypeError("scheduler must be a string.")

        scheduler_name = scheduler_name.strip().lower()

        if scheduler_name not in self.SUPPORTED_SCHEDULERS:
            raise ValueError(
                f"Unsupported scheduler '{scheduler_name}'. "
                f"Choose one of {self.SUPPORTED_SCHEDULERS}."
            )

        if scheduler_name == "step":
            step_size = self._positive_int(
                self._get(config, "step_size", 10),
                "step_size",
            )
            gamma = self._positive_float(
                self._get(config, "gamma", 0.1),
                "gamma",
            )
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=step_size,
                gamma=gamma,
            )

        if scheduler_name == "exponential":
            gamma = self._positive_float(
                self._get(config, "gamma", 0.95),
                "gamma",
            )
            return torch.optim.lr_scheduler.ExponentialLR(
                optimizer,
                gamma=gamma,
            )

        if scheduler_name == "cosine":
            t_max = self._positive_int(
                self._get(config, "t_max", 100),
                "t_max",
            )
            eta_min = self._non_negative_float(
                self._get(config, "eta_min", 0.0),
                "eta_min",
            )
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=t_max,
                eta_min=eta_min,
            )

        if scheduler_name == "plateau":
            mode = self._get(config, "mode", "min")
            if mode not in ("min", "max"):
                raise ValueError("mode must be 'min' or 'max'.")

            factor = self._positive_float(
                self._get(config, "factor", 0.1),
                "factor",
            )
            if factor >= 1.0:
                raise ValueError("factor must be less than 1.")

            patience = self._non_negative_int(
                self._get(config, "patience", 10),
                "patience",
            )
            threshold = self._non_negative_float(
                self._get(config, "threshold", 1e-4),
                "threshold",
            )
            threshold_mode = self._get(config, "threshold_mode", "rel")
            if threshold_mode not in ("rel", "abs"):
                raise ValueError(
                    "threshold_mode must be 'rel' or 'abs'."
                )

            cooldown = self._non_negative_int(
                self._get(config, "cooldown", 0),
                "cooldown",
            )
            min_lr = self._get(config, "min_lr", 0.0)
            eps = self._non_negative_float(
                self._get(config, "eps", 1e-8),
                "eps",
            )

            if isinstance(min_lr, (list, tuple)):
                min_lr = [
                    self._non_negative_float(value, "min_lr")
                    for value in min_lr
                ]
                if len(min_lr) != len(optimizer.param_groups):
                    raise ValueError(
                        "min_lr must contain one value per optimizer "
                        "parameter group."
                    )
            else:
                min_lr = self._non_negative_float(min_lr, "min_lr")

            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=mode,
                factor=factor,
                patience=patience,
                threshold=threshold,
                threshold_mode=threshold_mode,
                cooldown=cooldown,
                min_lr=min_lr,
                eps=eps,
            )

        raise RuntimeError("Scheduler dispatch reached an invalid state.")

    @staticmethod
    def _get(config: Any, key: str, default: Any) -> Any:
        if isinstance(config, dict):
            return config.get(key, default)

        if hasattr(config, "get") and callable(config.get):
            return config.get(key, default)

        return getattr(config, key, default)

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be positive.")

        return value

    @staticmethod
    def _non_negative_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

        if value < 0:
            raise ValueError(f"{name} cannot be negative.")

        return value

    @staticmethod
    def _positive_float(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number.")

        try:
            result = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{name} must be finite.") from exc

        if not math.isfinite(result) or result <= 0:
            raise ValueError(f"{name} must be finite and positive.")

        return result

    @staticmethod
    def _non_negative_float(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number.")

        try:
            result = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{name} must be finite.") from exc

        if not math.isfinite(result) or result < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

        return result

