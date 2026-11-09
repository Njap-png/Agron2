"""Rollout storage and bootstrapped return calculation for A2C."""

import math
from numbers import Integral, Real
from typing import Any

import torch


class A2CRolloutBuffer:
    """Store synchronous A2C transitions and calculate n-step returns."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Remove all stored transitions."""
        self.observations: list[torch.Tensor] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.values: list[float] = []
        self.next_values: list[float] = []
        self.terminated: list[bool] = []
        self.truncated: list[bool] = []

    def __len__(self) -> int:
        return len(self.rewards)

    @staticmethod
    def _validate_scalar(name: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        result = float(value)

        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite.")

        return result

    @staticmethod
    def _validate_flag(name: str, value: Any) -> bool:
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
        return value

    @staticmethod
    def _prepare_observation(observation: Any) -> torch.Tensor:
        try:
            tensor = torch.as_tensor(observation)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "observation must contain numerical values."
            ) from error

        if tensor.dtype == torch.bool or tensor.is_complex():
            raise TypeError("observation must contain real numerical values.")

        tensor = tensor.detach().to(dtype=torch.float32)

        if tensor.ndim != 1:
            raise ValueError("Each observation must be one-dimensional.")

        if tensor.numel() == 0:
            raise ValueError("Observation cannot be empty.")

        if not torch.isfinite(tensor).all().item():
            raise ValueError("Observation must contain finite values.")

        return tensor.cpu().clone()

    def add(
        self,
        observation: Any,
        action: Any,
        reward: Any,
        value: Any,
        next_value: Any,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Add one transition to the rollout."""

        observation_tensor = self._prepare_observation(observation)

        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer.")

        action = int(action)

        reward = self._validate_scalar("reward", reward)
        value = self._validate_scalar("value", value)
        next_value = self._validate_scalar("next_value", next_value)

        terminated = self._validate_flag("terminated", terminated)
        truncated = self._validate_flag("truncated", truncated)

        if terminated and truncated:
            raise ValueError(
                "A transition cannot be both terminated and truncated."
            )

        if self.observations:
            expected_shape = self.observations[0].shape

            if observation_tensor.shape != expected_shape:
                raise ValueError(
                    "All observations in a rollout must have the same shape."
                )

        self.observations.append(observation_tensor)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.next_values.append(next_value)
        self.terminated.append(terminated)
        self.truncated.append(truncated)

    def compute_returns(self, gamma: float = 0.99) -> torch.Tensor:
        """Calculate discounted returns with correct episode bootstrapping."""

        gamma = self._validate_scalar("gamma", gamma)

        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")

        if not self.rewards:
            raise ValueError("Cannot compute returns for an empty rollout.")

        returns = [0.0] * len(self)
        running_return = 0.0

        for index in reversed(range(len(self))):
            reward = self.rewards[index]

            if self.terminated[index]:
                # A true terminal state has no bootstrap value.
                running_return = reward

            elif self.truncated[index]:
                # Bootstrap at truncation, but do not cross the episode boundary.
                running_return = (
                    reward + gamma * self.next_values[index]
                )

            elif index == len(self) - 1:
                # The rollout ended before the environment episode ended.
                running_return = (
                    reward + gamma * self.next_values[index]
                )

            else:
                # Continue the return through the next transition.
                running_return = reward + gamma * running_return

            returns[index] = running_return

        result = torch.tensor(returns, dtype=torch.float32)

        if not torch.isfinite(result).all().item():
            raise ValueError("Computed returns contain non-finite values.")

        return result

    def get_batch(self) -> dict[str, torch.Tensor]:
        """Return stored rollout data as tensors."""

        if not self.rewards:
            raise ValueError("Cannot create a batch from an empty rollout.")

        return {
            "observations": torch.stack(self.observations),
            "actions": torch.tensor(self.actions, dtype=torch.long),
            "rewards": torch.tensor(self.rewards, dtype=torch.float32),
            "values": torch.tensor(self.values, dtype=torch.float32),
            "next_values": torch.tensor(
                self.next_values,
                dtype=torch.float32,
            ),
            "terminated": torch.tensor(
                self.terminated,
                dtype=torch.bool,
            ),
            "truncated": torch.tensor(
                self.truncated,
                dtype=torch.bool,
            ),
        }
