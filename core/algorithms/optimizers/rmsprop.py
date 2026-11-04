import math
from typing import Any

import torch
from torch import nn

from core.interfaces import AlgorithmInterface


class RMSpropAlgorithm(AlgorithmInterface):
    """RMSprop optimizer implementation for Agron."""

    algorithm_name = "rmsprop"

    def build(self, model: nn.Module, config: Any) -> torch.optim.RMSprop:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        learning_rate = self._get(config, "learning_rate", 0.001)
        weight_decay = self._get(config, "weight_decay", 0.0)
        alpha = self._get(config, "alpha", 0.99)
        epsilon = self._get(config, "epsilon", 1e-8)
        momentum = self._get(config, "momentum", 0.0)
        centered = self._get(config, "centered", False)

        self._validate(
            learning_rate,
            weight_decay,
            alpha,
            epsilon,
            momentum,
            centered,
        )

        return torch.optim.RMSprop(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            alpha=alpha,
            eps=epsilon,
            momentum=momentum,
            centered=centered,
        )

    @staticmethod
    def _get(config: Any, key: str, default: Any) -> Any:
        if isinstance(config, dict):
            return config.get(key, default)

        if hasattr(config, "get"):
            return config.get(key, default)

        return getattr(config, key, default)

    @staticmethod
    def _validate(
        learning_rate: float,
        weight_decay: float,
        alpha: float,
        epsilon: float,
        momentum: float,
        centered: bool,
    ) -> None:
        values = {
            "learning_rate": (learning_rate, True),
            "weight_decay": (weight_decay, False),
            "alpha": (alpha, False),
            "epsilon": (epsilon, True),
            "momentum": (momentum, False),
        }

        for name, (value, strictly_positive) in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or (value <= 0 if strictly_positive else value < 0)
            ):
                requirement = "positive" if strictly_positive else "non-negative"
                raise ValueError(f"{name} must be a finite {requirement} number.")

        if alpha >= 1:
            raise ValueError("alpha must be less than 1.")

        if not isinstance(centered, bool):
            raise ValueError("centered must be a boolean.")
