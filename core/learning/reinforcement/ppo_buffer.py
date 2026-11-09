"""Rollout storage and advantage estimation for PPO."""

import math
from numbers import Integral, Real
from typing import Any

import torch


class PPORolloutBuffer:
    """
    Store on-policy experience and calculate GAE advantages and returns.

    Each transition stores its own next-state value so that truncated
    episodes can bootstrap correctly without leaking GAE across episodes.
    """

    def __init__(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        self._validate_probability("gamma", gamma)
        self._validate_probability("gae_lambda", gae_lambda)

        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)

        self.clear()

    @staticmethod
    def _validate_probability(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    @staticmethod
    def _validate_finite_real(name: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        result = float(value)

        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite.")

        return result

    @staticmethod
    def _prepare_tensor(
        name: str,
        value: Any,
        *,
        dtype: torch.dtype,
        allow_scalar: bool = False,
    ) -> torch.Tensor:
        try:
            tensor = torch.as_tensor(value, dtype=dtype).detach().cpu().clone()
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(f"{name} must contain valid numeric values.") from error

        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} must contain finite values.")

        if allow_scalar and tensor.ndim == 0:
            return tensor

        if tensor.ndim != 1 or tensor.numel() == 0:
            raise ValueError(
                f"{name} must be a non-empty one-dimensional value."
            )

        return tensor

    @staticmethod
    def validate_transition_metadata(
        reward: Any,
        value: Any,
        log_probability: Any,
        terminated: Any,
        truncated: Any,
    ) -> tuple[float, float, float, bool, bool]:
        """Validate transition metadata before processing a transition."""

        if not isinstance(terminated, bool):
            raise TypeError("terminated must be a boolean.")

        if not isinstance(truncated, bool):
            raise TypeError("truncated must be a boolean.")

        reward_value = PPORolloutBuffer._validate_finite_real(
            "reward",
            reward,
        )
        state_value = PPORolloutBuffer._validate_finite_real(
            "value",
            value,
        )
        old_log_probability = PPORolloutBuffer._validate_finite_real(
            "log_probability",
            log_probability,
        )

        return (
            reward_value,
            state_value,
            old_log_probability,
            terminated,
            truncated,
        )

    def add(
        self,
        observation: Any,
        action: Any,
        reward: float,
        value: float,
        log_probability: float,
        next_value: float,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Add one environment transition to the rollout."""

        (
            reward_value,
            state_value,
            old_log_probability,
            terminated,
            truncated,
        ) = self.validate_transition_metadata(
            reward,
            value,
            log_probability,
            terminated,
            truncated,
        )

        observation_tensor = self._prepare_tensor(
            "observation",
            observation,
            dtype=torch.float32,
        )

        if isinstance(action, bool):
            raise TypeError("action cannot be a boolean.")

        if isinstance(action, torch.Tensor):
            if action.is_complex() or action.dtype == torch.bool:
                raise TypeError("action must contain real numeric values.")

            action_dtype = (
                torch.long
                if not action.is_floating_point()
                else torch.float32
            )
        else:
            if isinstance(action, Real):
                action_dtype = (
                    torch.long
                    if isinstance(action, Integral)
                    else torch.float32
                )
            else:
                try:
                    action_tensor_check = torch.as_tensor(action)
                except (TypeError, ValueError, RuntimeError) as error:
                    raise TypeError(
                        "action must contain numeric values."
                    ) from error

                if action_tensor_check.dtype == torch.bool or (
                    action_tensor_check.is_complex()
                ):
                    raise TypeError("action must contain real numeric values.")

                action_dtype = (
                    torch.long
                    if not action_tensor_check.is_floating_point()
                    else torch.float32
                )

        action_tensor = self._prepare_tensor(
            "action",
            action,
            dtype=action_dtype,
            allow_scalar=True,
        )

        next_state_value = self._validate_finite_real(
            "next_value",
            next_value,
        )

        if self.observations and (
            observation_tensor.shape != self.observations[0].shape
        ):
            raise ValueError("All observations must have the same shape.")

        if self.actions and (
            action_tensor.shape != self.actions[0].shape
            or action_tensor.dtype != self.actions[0].dtype
        ):
            raise ValueError(
                "All actions must have the same shape and dtype."
            )

        self.observations.append(observation_tensor)
        self.actions.append(action_tensor)
        self.rewards.append(reward_value)
        self.values.append(state_value)
        self.log_probabilities.append(old_log_probability)
        self.next_values.append(next_state_value)
        self.terminated.append(terminated)
        self.truncated.append(truncated)

    def compute_returns_and_advantages(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate generalized advantages and value targets.

        Termination prevents bootstrapping and stops GAE.
        Truncation permits bootstrapping but stops GAE.
        """

        if not self:
            raise RuntimeError("Cannot calculate advantages from an empty buffer.")

        advantages = torch.zeros(len(self), dtype=torch.float32)
        gae = 0.0

        for index in reversed(range(len(self))):
            bootstrap_mask = 0.0 if self.terminated[index] else 1.0

            continuation_mask = (
                0.0
                if self.terminated[index] or self.truncated[index]
                else 1.0
            )

            delta = (
                self.rewards[index]
                + self.gamma
                * bootstrap_mask
                * self.next_values[index]
                - self.values[index]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * continuation_mask
                * gae
            )

            if (
                not torch.isfinite(torch.tensor(gae, dtype=torch.float64)).item()
                or abs(gae) > torch.finfo(torch.float32).max
            ):
                raise ValueError("PPO produced non-finite advantages.")

            advantages[index] = gae

        if not torch.isfinite(advantages).all().item():
            raise ValueError("PPO produced non-finite advantages.")

        values = torch.tensor(self.values, dtype=torch.float32)
        returns = advantages + values

        if not torch.isfinite(returns).all().item():
            raise ValueError("PPO produced non-finite returns.")

        return advantages, returns

    def get_batch(self) -> dict[str, torch.Tensor]:
        """Return the complete rollout as a PyTorch training batch."""

        if not self:
            raise RuntimeError("Cannot create a batch from an empty buffer.")

        advantages, returns = self.compute_returns_and_advantages()

        return {
            "observations": torch.stack(self.observations),
            "actions": torch.stack(self.actions),
            "old_log_probabilities": torch.tensor(
                self.log_probabilities,
                dtype=torch.float32,
            ),
            "values": torch.tensor(self.values, dtype=torch.float32),
            "advantages": advantages,
            "returns": returns,
        }

    def clear(self) -> None:
        """Remove all stored rollout transitions."""

        self.observations: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.rewards: list[float] = []
        self.values: list[float] = []
        self.log_probabilities: list[float] = []
        self.next_values: list[float] = []
        self.terminated: list[bool] = []
        self.truncated: list[bool] = []

    def __len__(self) -> int:
        return len(self.rewards)

    def __bool__(self) -> bool:
        return len(self) > 0
