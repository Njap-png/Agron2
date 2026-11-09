"""Actor-critic neural network for Advantage Actor-Critic (A2C)."""

import math
from numbers import Integral
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical


class A2CActorCritic(nn.Module):
    """Shared-feature actor-critic network for discrete action spaces."""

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

        self.feature_extractor = nn.Sequential(*layers)
        self.actor = nn.Linear(input_dim, self.action_dim)
        self.critic = nn.Linear(input_dim, 1)

    @staticmethod
    def _validate_dimension(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    def _prepare_observations(self, observations: Any) -> torch.Tensor:
        """Convert observations to a validated batch on the network device."""

        try:
            tensor = torch.as_tensor(observations)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "observations must contain numerical values."
            ) from error

        if tensor.dtype == torch.bool:
            raise TypeError("observations must not contain booleans.")

        if tensor.is_complex():
            raise TypeError("observations must contain real values.")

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

        return tensor.to(device=self.actor.weight.device)

    def forward(
        self,
        observations: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return action logits [batch, action_dim] and values [batch]."""

        tensor = self._prepare_observations(observations)
        features = self.feature_extractor(tensor)

        logits = self.actor(features)
        values = self.critic(features).squeeze(-1)

        return logits, values

    def get_distribution(self, observations: Any) -> Categorical:
        """Create the categorical policy distribution."""

        logits, _ = self.forward(observations)
        return Categorical(logits=logits)

    def evaluate_actions(
        self,
        observations: Any,
        actions: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return action log probabilities, state values and entropy."""

        logits, values = self.forward(observations)

        try:
            action_tensor = torch.as_tensor(actions)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError("actions must contain integer values.") from error

        if action_tensor.dtype == torch.bool or action_tensor.is_complex():
            raise TypeError("actions must contain integer values.")

        if action_tensor.is_floating_point():
            raise TypeError("discrete actions must be integers.")

        if action_tensor.ndim == 2 and action_tensor.shape[1] == 1:
            action_tensor = action_tensor.squeeze(-1)

        if action_tensor.ndim != 1:
            raise ValueError("actions must have shape [batch].")

        if action_tensor.shape[0] != values.shape[0]:
            raise ValueError(
                "Action batch size must match observation batch size."
            )

        action_tensor = action_tensor.to(
            device=values.device,
            dtype=torch.long,
        )

        if torch.any(action_tensor < 0) or torch.any(
            action_tensor >= self.action_dim
        ):
            raise ValueError("Action is outside the valid action range.")

        distribution = Categorical(logits=logits)

        return (
            distribution.log_prob(action_tensor),
            values,
            distribution.entropy(),
        )

    @torch.no_grad()
    def act(
        self,
        observations: Any,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select actions and return actions, log probabilities and values."""

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        distribution = self.get_distribution(observations)
        _, values = self.forward(observations)

        if deterministic:
            actions = distribution.logits.argmax(dim=-1)
        else:
            actions = torch.multinomial(
                distribution.probs,
                num_samples=1,
                generator=generator,
            ).squeeze(-1)

        log_probabilities = distribution.log_prob(actions)

        return actions, log_probabilities, values

    @torch.no_grad()
    def predict(
        self,
        observations: Any,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Predict actions without returning training metadata."""

        actions, _, _ = self.act(
            observations,
            deterministic=deterministic,
        )
        return actions
