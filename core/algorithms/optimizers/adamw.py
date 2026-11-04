from typing import Any

import torch
from torch import nn

from core.interfaces import AlgorithmInterface


class AdamWAlgorithm(AlgorithmInterface):
    """AdamW optimizer implementation for Agron."""

    algorithm_name = "adamw"

    def build(
        self,
        model: nn.Module,
        config: Any,
    ) -> torch.optim.AdamW:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a PyTorch nn.Module.")

        learning_rate = self._get(config, "learning_rate", 0.0003)
        weight_decay = self._get(config, "weight_decay", 0.1)
        betas = self._get(config, "betas", (0.9, 0.999))
        epsilon = self._get(config, "epsilon", 1e-8)

        self._validate(
            learning_rate,
            weight_decay,
            betas,
            epsilon,
        )

        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=epsilon,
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
        betas: tuple[float, float],
        epsilon: float,
    ) -> None:
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not 0 < learning_rate < float("inf")
        ):
            raise ValueError("learning_rate must be a positive finite number.")

        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or not 0 <= weight_decay < float("inf")
        ):
            raise ValueError("weight_decay must be a non-negative finite number.")

        if (
            not isinstance(betas, (tuple, list))
            or len(betas) != 2
        ):
            raise ValueError("betas must contain exactly two values.")

        if any(
            isinstance(beta, bool)
            or not isinstance(beta, (int, float))
            or not 0 <= beta < 1
            for beta in betas
        ):
            raise ValueError("Each beta must be in the range [0, 1).")

        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not 0 < epsilon < float("inf")
        ):
            raise ValueError("epsilon must be a positive finite number.")
