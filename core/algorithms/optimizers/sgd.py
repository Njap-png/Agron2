import math
from typing import Any

import torch
from torch import nn

from core.interfaces import AlgorithmInterface


class SGDAlgorithm(AlgorithmInterface):
    """SGD optimizer with optional momentum."""

    algorithm_name = "sgd"

    def build(self, model: nn.Module, config: Any) -> torch.optim.SGD:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        learning_rate = self._get(config, "learning_rate", 0.01)
        weight_decay = self._get(config, "weight_decay", 0.0)
        momentum = self._get(config, "momentum", 0.9)
        dampening = self._get(config, "dampening", 0.0)
        nesterov = self._get(config, "nesterov", False)

        self._validate(
            learning_rate,
            weight_decay,
            momentum,
            dampening,
            nesterov,
        )

        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=momentum,
            dampening=dampening,
            nesterov=nesterov,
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
        momentum: float,
        dampening: float,
        nesterov: bool,
    ) -> None:
        values = {
            "learning_rate": (learning_rate, True),
            "weight_decay": (weight_decay, False),
            "momentum": (momentum, False),
            "dampening": (dampening, False),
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

        if not isinstance(nesterov, bool):
            raise ValueError("nesterov must be a boolean.")

        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError(
                "Nesterov momentum requires momentum > 0 and dampening = 0."
            )
