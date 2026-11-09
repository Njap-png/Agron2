"""Actor and critic networks for Deep Deterministic Policy Gradient."""

import math
from numbers import Integral, Real
from typing import Any

import torch
from torch import nn


class DDPGActor(nn.Module):
    """Deterministic actor that produces bounded continuous actions."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        action_low: Any = -1.0,
        action_high: Any = 1.0,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()

        self._validate_dimension("observation_dim", observation_dim)
        self._validate_dimension("action_dim", action_dim)

        if not isinstance(hidden_dims, (tuple, list)) or not hidden_dims:
            raise ValueError("hidden_dims must be a non-empty tuple or list.")

        validated_dims = []
        for dimension in hidden_dims:
            self._validate_dimension("hidden dimension", dimension)
            validated_dims.append(int(dimension))

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(validated_dims)

        low = self._prepare_action_bound("action_low", action_low)
        high = self._prepare_action_bound("action_high", action_high)

        if not torch.all(low < high).item():
            raise ValueError("Every action_low value must be less than action_high.")

        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)

        self.network = self._build_network(
            self.observation_dim,
            self.hidden_dims,
            self.action_dim,
        )

    @staticmethod
    def _validate_dimension(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    def _prepare_action_bound(self, name: str, value: Any) -> torch.Tensor:
        if isinstance(value, bool) or (
            isinstance(value, (list, tuple))
            and any(isinstance(item, bool) for item in value)
        ):
            raise TypeError(f"{name} must contain real numerical values.")

        try:
            tensor = torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(f"{name} must contain numerical values.") from error

        if tensor.dtype == torch.bool or tensor.is_complex():
            raise TypeError(f"{name} must contain real numerical values.")

        tensor = tensor.to(dtype=torch.float32)

        if tensor.ndim == 0:
            tensor = tensor.repeat(self.action_dim)
        elif tensor.ndim == 1 and tensor.shape[0] == 1:
            tensor = tensor.repeat(self.action_dim)
        elif tensor.ndim != 1 or tensor.shape[0] != self.action_dim:
            raise ValueError(
                f"{name} must be a scalar or have shape [action_dim]."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"{name} must contain finite values.")

        return tensor.detach().clone()

    @staticmethod
    def _build_network(
        input_dim: int,
        hidden_dims: tuple[int, ...],
        output_dim: int,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, output_dim))
        return nn.Sequential(*layers)

    def _prepare_observations(self, observations: Any) -> torch.Tensor:
        try:
            tensor = torch.as_tensor(observations)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError("observations must contain numerical values.") from error

        if tensor.dtype == torch.bool or tensor.is_complex():
            raise TypeError("observations must contain real numerical values.")

        tensor = tensor.to(dtype=torch.float32)

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim != 2:
            raise ValueError(
                "observations must have shape [batch, observation_dim]."
            )

        if tensor.shape[0] == 0:
            raise ValueError("Observation batch cannot be empty.")

        if tensor.shape[1] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {tensor.shape[1]}."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError("observations must contain finite values.")

        return tensor.to(device=self.action_low.device)

    def forward(self, observations: Any) -> torch.Tensor:
        """Return actions with the configured bounds."""

        tensor = self._prepare_observations(observations)
        normalized_actions = torch.tanh(self.network(tensor))

        action_scale = (self.action_high - self.action_low) / 2.0
        action_bias = (self.action_high + self.action_low) / 2.0

        return action_bias + action_scale * normalized_actions


class DDPGCritic(nn.Module):
    """Critic that estimates Q-values for observation-action pairs."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()

        DDPGActor._validate_dimension("observation_dim", observation_dim)
        DDPGActor._validate_dimension("action_dim", action_dim)

        if not isinstance(hidden_dims, (tuple, list)) or not hidden_dims:
            raise ValueError("hidden_dims must be a non-empty tuple or list.")

        validated_dims = []
        for dimension in hidden_dims:
            DDPGActor._validate_dimension("hidden dimension", dimension)
            validated_dims.append(int(dimension))

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(validated_dims)

        self.network = DDPGActor._build_network(
            self.observation_dim + self.action_dim,
            self.hidden_dims,
            1,
        )

    def _prepare_inputs(
        self,
        observations: Any,
        actions: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            observation_tensor = torch.as_tensor(observations)
            action_tensor = torch.as_tensor(actions)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "Observations and actions must contain numerical values."
            ) from error

        if (
            observation_tensor.dtype == torch.bool
            or action_tensor.dtype == torch.bool
            or observation_tensor.is_complex()
            or action_tensor.is_complex()
        ):
            raise TypeError("Observations and actions must be real-valued.")

        observation_tensor = observation_tensor.to(dtype=torch.float32)
        action_tensor = action_tensor.to(dtype=torch.float32)

        if observation_tensor.ndim == 1:
            observation_tensor = observation_tensor.unsqueeze(0)

        if action_tensor.ndim == 1:
            if self.action_dim == 1:
                action_tensor = action_tensor.unsqueeze(-1)
            else:
                action_tensor = action_tensor.unsqueeze(0)

        if observation_tensor.ndim != 2:
            raise ValueError("Observations must have shape [batch, observation_dim].")

        if action_tensor.ndim != 2:
            raise ValueError("Actions must have shape [batch, action_dim].")

        if observation_tensor.shape[0] == 0:
            raise ValueError("Observation batch cannot be empty.")

        if observation_tensor.shape[1] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {observation_tensor.shape[1]}."
            )

        if action_tensor.shape[1] != self.action_dim:
            raise ValueError(
                f"Expected action dimension {self.action_dim}, "
                f"received {action_tensor.shape[1]}."
            )

        if observation_tensor.shape[0] != action_tensor.shape[0]:
            raise ValueError("Observation and action batch sizes must match.")

        if not torch.isfinite(observation_tensor).all().item():
            raise ValueError("Observations must contain finite values.")

        if not torch.isfinite(action_tensor).all().item():
            raise ValueError("Actions must contain finite values.")

        device = next(self.network.parameters()).device

        return (
            observation_tensor.to(device=device),
            action_tensor.to(device=device),
        )

    def forward(self, observations: Any, actions: Any) -> torch.Tensor:
        """Return one Q-value for each observation-action pair."""

        observation_tensor, action_tensor = self._prepare_inputs(
            observations,
            actions,
        )

        combined = torch.cat(
            [observation_tensor, action_tensor],
            dim=-1,
        )

        return self.network(combined).squeeze(-1)
