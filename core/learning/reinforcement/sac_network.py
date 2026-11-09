"""Stochastic actor and critic networks for Soft Actor-Critic."""

from numbers import Integral
from typing import Any

import torch
from torch import nn
from torch.distributions import Normal

from core.learning.reinforcement.ddpg_network import DDPGActor, DDPGCritic


class SACActor(nn.Module):
    """Squashed Gaussian policy with bounded continuous actions."""

    LOG_STD_MIN = -20.0
    LOG_STD_MAX = 2.0
    EPSILON = 1e-6

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        action_low: Any = -1.0,
        action_high: Any = 1.0,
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

        low = self._prepare_action_bound("action_low", action_low)
        high = self._prepare_action_bound("action_high", action_high)

        if not torch.all(low < high).item():
            raise ValueError("Every action_low value must be less than action_high.")

        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)

        self.register_buffer(
            "action_scale",
            (high - low) / 2.0,
        )
        self.register_buffer(
            "action_bias",
            (high + low) / 2.0,
        )

        layers = []
        input_dim = self.observation_dim

        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim

        self.feature_network = nn.Sequential(*layers)
        self.mean_head = nn.Linear(input_dim, self.action_dim)
        self.log_std_head = nn.Linear(input_dim, self.action_dim)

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

    def distribution_parameters(
        self,
        observations: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Gaussian mean and bounded log standard deviation."""

        tensor = self._prepare_observations(observations)
        features = self.feature_network(tensor)

        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(
            self.LOG_STD_MIN,
            self.LOG_STD_MAX,
        )

        return mean, log_std

    def sample(
        self,
        observations: Any,
        deterministic: bool = False,
        with_log_prob: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Sample bounded actions and optionally return corrected log probabilities."""

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        if not isinstance(with_log_prob, bool):
            raise TypeError("with_log_prob must be a boolean.")

        mean, log_std = self.distribution_parameters(observations)
        distribution = Normal(mean, log_std.exp())

        pre_tanh = mean if deterministic else distribution.rsample()
        normalized_action = torch.tanh(pre_tanh)

        actions = self.action_bias + self.action_scale * normalized_action

        log_prob = None

        if with_log_prob:
            gaussian_log_prob = distribution.log_prob(pre_tanh)

            tanh_correction = torch.log(
                1.0 - normalized_action.pow(2) + self.EPSILON
            )

            scale_correction = torch.log(self.action_scale)

            log_prob = (
                gaussian_log_prob
                - tanh_correction
                - scale_correction
            ).sum(dim=-1)

        if not torch.isfinite(actions).all().item():
            raise ValueError("SAC actor produced non-finite actions.")

        if log_prob is not None and not torch.isfinite(log_prob).all().item():
            raise ValueError("SAC actor produced non-finite log probabilities.")

        return actions, log_prob

    def forward(self, observations: Any) -> torch.Tensor:
        """Return deterministic bounded actions using the Gaussian mean."""

        actions, _ = self.sample(
            observations,
            deterministic=True,
            with_log_prob=False,
        )
        return actions


class SACCritic(DDPGCritic):
    """State-action value network used by SAC."""

    pass
