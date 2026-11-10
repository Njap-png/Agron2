"""Validated datasets for expert demonstrations."""

from numbers import Integral
from typing import Any

import torch
from torch.utils.data import Dataset


class DemonstrationDataset(Dataset[dict[str, torch.Tensor]]):
    """Store observation/action pairs for discrete-action imitation learning."""

    def __init__(
        self,
        observations: Any,
        actions: Any,
        action_dim: int | None = None,
    ) -> None:
        if action_dim is not None:
            if isinstance(action_dim, bool) or not isinstance(action_dim, Integral):
                raise TypeError("action_dim must be a positive integer.")
            if action_dim <= 0:
                raise ValueError("action_dim must be positive.")

        try:
            observation_tensor = torch.as_tensor(observations)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "Observations must be convertible to a numerical tensor."
            ) from error

        if observation_tensor.dtype == torch.bool or observation_tensor.is_complex():
            raise TypeError("Observations must contain real numerical values.")

        observation_tensor = observation_tensor.to(dtype=torch.float32)

        if observation_tensor.ndim != 2:
            raise ValueError(
                "Observations must have shape [samples, observation_dim]."
            )

        if observation_tensor.shape[0] == 0:
            raise ValueError("The demonstration dataset cannot be empty.")

        if observation_tensor.shape[1] == 0:
            raise ValueError("Observation dimension must be positive.")

        if not torch.isfinite(observation_tensor).all().item():
            raise ValueError("Observation values must be finite.")

        try:
            action_tensor = torch.as_tensor(actions)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "Actions must be convertible to an integer tensor."
            ) from error

        if (
            action_tensor.dtype == torch.bool
            or action_tensor.is_floating_point()
            or action_tensor.is_complex()
        ):
            raise TypeError("Actions must contain integer action indices.")

        if action_tensor.ndim != 1:
            raise ValueError("Actions must have shape [samples].")

        if action_tensor.shape[0] != observation_tensor.shape[0]:
            raise ValueError(
                "Observations and actions must contain the same number of samples."
            )

        action_tensor = action_tensor.to(dtype=torch.long)

        if (action_tensor < 0).any().item():
            raise ValueError("Action indices cannot be negative.")

        if action_dim is not None and (action_tensor >= action_dim).any().item():
            raise ValueError("An action index is outside the configured action range.")

        self.observations = observation_tensor.detach().to(
            device="cpu", dtype=torch.float32
        ).clone()
        self.actions = action_tensor.detach().to(
            device="cpu", dtype=torch.long
        ).clone()
        self.action_dim = int(action_dim) if action_dim is not None else None

    def __len__(self) -> int:
        return self.observations.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "observations": self.observations[index],
            "actions": self.actions[index],
        }