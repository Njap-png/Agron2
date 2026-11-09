"""Categorical policy network for the REINFORCE algorithm."""

import math
from numbers import Integral
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical


class REINFORCEPolicyNetwork(nn.Module):
    """MLP policy network for discrete-action reinforcement learning."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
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

        layers: list[nn.Module] = []
        input_dim = self.observation_dim

        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh(),
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, self.action_dim))
        self.policy = nn.Sequential(*layers)

    @staticmethod
    def _validate_dimension(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    def _prepare_observations(self, observations: Any) -> torch.Tensor:
        """Convert and validate a batch of observations."""

        if isinstance(observations, torch.Tensor):
            if observations.dtype == torch.bool or observations.is_complex():
                raise TypeError("Observations must contain real numeric values.")

            tensor = observations.to(dtype=torch.float32)
        else:
            try:
                tensor = torch.as_tensor(
                    observations,
                    dtype=torch.float32,
                )
            except (TypeError, ValueError, RuntimeError) as error:
                raise TypeError(
                    "Observations must contain numeric values."
                ) from error

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim != 2:
            raise ValueError(
                "Observations must have shape [batch, observation_dim]."
            )

        if tensor.shape[0] == 0:
            raise ValueError("Observation batch cannot be empty.")

        if tensor.shape[1] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {tensor.shape[1]}."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError("Observations must contain finite values.")

        return tensor.to(device=next(self.parameters()).device)

    def forward(self, observations: Any) -> torch.Tensor:
        """Return action logits with shape [batch, action_dim]."""

        tensor = self._prepare_observations(observations)
        return self.policy(tensor)

    def get_distribution(self, observations: Any) -> Categorical:
        """Build a categorical action distribution."""

        return Categorical(logits=self.forward(observations))

    def evaluate_actions(
        self,
        observations: Any,
        actions: Any,
    ) -> torch.Tensor:
        """Return log probabilities for supplied discrete actions."""

        logits = self.forward(observations)

        if isinstance(actions, torch.Tensor):
            if (
                actions.dtype == torch.bool
                or actions.is_floating_point()
                or actions.is_complex()
            ):
                raise TypeError("Actions must contain integer values.")

            action_tensor = actions.to(device=logits.device)
        else:
            try:
                action_tensor = torch.as_tensor(
                    actions,
                    device=logits.device,
                )
            except (TypeError, ValueError, RuntimeError) as error:
                raise TypeError("Actions must contain integer values.") from error

            if (
                action_tensor.dtype == torch.bool
                or action_tensor.is_floating_point()
                or action_tensor.is_complex()
            ):
                raise TypeError("Actions must contain integer values.")

        if action_tensor.ndim == 0:
            action_tensor = action_tensor.unsqueeze(0)

        if action_tensor.ndim == 2 and action_tensor.shape[1] == 1:
            action_tensor = action_tensor.squeeze(-1)

        if action_tensor.ndim != 1:
            raise ValueError("Actions must have shape [batch].")

        if action_tensor.shape[0] != logits.shape[0]:
            raise ValueError(
                "Action batch size must match observation batch size."
            )

        if torch.any(action_tensor < 0) or torch.any(
            action_tensor >= self.action_dim
        ):
            raise ValueError("Action is outside the valid action range.")

        return Categorical(logits=logits).log_prob(action_tensor.long())

    @torch.no_grad()
    def act(
        self,
        observations: Any,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Select actions without tracking gradients.

        Returns:
            actions: [batch]
            log_probabilities: [batch]
        """

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        logits = self.forward(observations)
        distribution = Categorical(logits=logits)

        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = torch.multinomial(
                distribution.probs,
                num_samples=1,
                generator=generator,
            ).squeeze(-1)

        log_probabilities = distribution.log_prob(actions)

        return actions, log_probabilities

    @torch.no_grad()
    def predict(
        self,
        observations: Any,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Return actions without gradients."""

        actions, _ = self.act(
            observations,
            deterministic=deterministic,
        )
        return actions
