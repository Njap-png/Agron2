"""Actor-critic neural network for Proximal Policy Optimization."""

import math
from numbers import Integral
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical, Normal


class PPOActorCritic(nn.Module):
    """
    Actor-critic network supporting discrete and continuous action spaces.

    Discrete policies use a categorical distribution.
    Continuous policies use a diagonal Gaussian distribution.
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        continuous: bool = False,
        hidden_dims: tuple[int, ...] = (128, 128),
        initial_log_std: float = 0.0,
    ) -> None:
        super().__init__()

        self._validate_dimension("observation_dim", observation_dim)
        self._validate_dimension("action_dim", action_dim)

        if not isinstance(continuous, bool):
            raise TypeError("continuous must be a boolean.")

        if (
            not isinstance(hidden_dims, (tuple, list))
            or not hidden_dims
        ):
            raise ValueError("hidden_dims must be a non-empty tuple or list.")

        validated_dims = []

        for dimension in hidden_dims:
            self._validate_dimension("hidden dimension", dimension)
            validated_dims.append(int(dimension))

        if isinstance(initial_log_std, bool) or not isinstance(
            initial_log_std, (int, float)
        ):
            raise TypeError("initial_log_std must be a real number.")

        if not math.isfinite(float(initial_log_std)):
            raise ValueError("initial_log_std must be finite.")

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.continuous = continuous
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

        if self.continuous:
            self.log_std = nn.Parameter(
                torch.full(
                    (self.action_dim,),
                    float(initial_log_std),
                )
            )
        else:
            self.register_parameter("log_std", None)

    @staticmethod
    def _validate_dimension(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    def _prepare_observations(
        self,
        observations: Any,
    ) -> torch.Tensor:
        """Convert and validate observations."""

        if isinstance(observations, torch.Tensor):
            if observations.is_complex():
                raise TypeError("observations must be real-valued.")
            tensor = observations.to(dtype=torch.float32)
        else:
            try:
                tensor = torch.as_tensor(
                    observations,
                    dtype=torch.float32,
                )
            except (TypeError, ValueError, RuntimeError) as error:
                raise TypeError(
                    "observations must contain numeric values."
                ) from error

        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim != 2:
            raise ValueError(
                "observations must have shape [batch, observation_dim]."
            )

        if tensor.shape[1] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {tensor.shape[1]}."
            )

        if tensor.shape[0] == 0:
            raise ValueError("Observation batch cannot be empty.")

        if not torch.isfinite(tensor).all():
            raise ValueError("observations must contain finite values.")

        return tensor.to(device=self.actor.weight.device)

    def forward(
        self,
        observations: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return policy parameters and state values.

        Discrete:
            policy output: action logits [batch, action_dim]

        Continuous:
            policy output: Gaussian means [batch, action_dim]

        Values:
            [batch]
        """

        tensor = self._prepare_observations(observations)
        features = self.feature_extractor(tensor)

        policy_output = self.actor(features)
        values = self.critic(features).squeeze(-1)

        return policy_output, values

    def get_distribution(self, observations: Any):
        """Build the action distribution for the supplied observations."""

        policy_output, _ = self.forward(observations)

        if self.continuous:
            log_std = self.log_std.clamp(-20.0, 2.0)
            standard_deviation = log_std.exp().expand_as(policy_output)

            return Normal(policy_output, standard_deviation)

        return Categorical(logits=policy_output)

    def evaluate_actions(
        self,
        observations: Any,
        actions: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions.

        Returns:
            log probabilities, state values, entropy
        """

        distribution = self.get_distribution(observations)
        _, values = self.forward(observations)

        if self.continuous:
            action_tensor = torch.as_tensor(
                actions,
                dtype=torch.float32,
                device=values.device,
            )

            if action_tensor.ndim == 1 and self.action_dim == 1:
                action_tensor = action_tensor.unsqueeze(-1)

            if action_tensor.shape != (
                values.shape[0],
                self.action_dim,
            ):
                raise ValueError(
                    "Continuous actions must have shape "
                    "[batch, action_dim]."
                )

            if not torch.isfinite(action_tensor).all():
                raise ValueError("Actions must contain finite values.")

            log_probabilities = distribution.log_prob(
                action_tensor
            ).sum(dim=-1)

            entropy = distribution.entropy().sum(dim=-1)

        else:
            action_tensor = torch.as_tensor(
                actions,
                device=values.device,
            )

            if action_tensor.is_floating_point() or action_tensor.is_complex():
                raise TypeError("Discrete actions must contain integers.")

            if action_tensor.ndim == 2 and action_tensor.shape[1] == 1:
                action_tensor = action_tensor.squeeze(-1)

            if action_tensor.ndim != 1:
                raise ValueError(
                    "Discrete actions must have shape [batch]."
                )

            if action_tensor.shape[0] != values.shape[0]:
                raise ValueError(
                    "Action batch size must match observation batch size."
                )

            if torch.any(action_tensor < 0) or torch.any(
                action_tensor >= self.action_dim
            ):
                raise ValueError("Discrete action is outside valid bounds.")

            log_probabilities = distribution.log_prob(
                action_tensor.long()
            )

            entropy = distribution.entropy()

        return log_probabilities, values, entropy

    @torch.no_grad()
    def act(
        self,
        observations: Any,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select actions without tracking gradients.

        Returns:
            actions, log probabilities, state values
        """

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        distribution = self.get_distribution(observations)
        _, values = self.forward(observations)

        if deterministic:
            if self.continuous:
                actions = distribution.mean
            else:
                actions = distribution.logits.argmax(dim=-1)
        else:
            if self.continuous:
                noise = torch.randn(
                    distribution.mean.shape,
                    dtype=distribution.mean.dtype,
                    device=distribution.mean.device,
                    generator=generator,
                )
                actions = (
                    distribution.mean
                    + distribution.stddev * noise
                )
            else:
                actions = torch.multinomial(
                    distribution.probs,
                    num_samples=1,
                    generator=generator,
                ).squeeze(-1)

        if self.continuous:
            log_probabilities = distribution.log_prob(
                actions
            ).sum(dim=-1)
        else:
            log_probabilities = distribution.log_prob(actions)

        return actions, log_probabilities, values

    @torch.no_grad()
    def predict(
        self,
        observations: Any,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Return actions only, without gradients."""

        actions, _, _ = self.act(
            observations,
            deterministic=deterministic,
        )

        return actions
