"""REINFORCE episodic Monte Carlo policy-gradient algorithm."""

import copy
import math
from contextlib import nullcontext
from numbers import Integral, Real
from typing import Any

import torch
from torch import nn

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.reinforce_network import (
    REINFORCEPolicyNetwork,
)


class REINFORCE(BaseLearningAlgorithmInterface):
    """
    Vanilla REINFORCE with complete-episode discounted returns.

    Supports discrete action spaces and on-policy episode collection.
    """

    learning_algorithm_name = "reinforce"

    def __init__(
        self,
        observation_dim: int | None = None,
        action_dim: int | None = None,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        hidden_dims: tuple[int, ...] = (128, 128),
        normalize_returns: bool = False,
        gradient_clip: float | None = 1.0,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ) -> None:
        self._validate_positive_real("learning_rate", learning_rate)
        self._validate_probability("gamma", gamma)

        if not isinstance(normalize_returns, bool):
            raise TypeError("normalize_returns must be a boolean.")

        if gradient_clip is not None:
            self._validate_positive_real("gradient_clip", gradient_clip)

        if not isinstance(hidden_dims, tuple) or not hidden_dims:
            raise ValueError("hidden_dims must be a non-empty tuple.")

        for dimension in hidden_dims:
            self._validate_positive_integer("hidden dimension", dimension)

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise TypeError("seed must be an integer or None.")

        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.hidden_dims = tuple(int(item) for item in hidden_dims)
        self.normalize_returns = normalize_returns
        self.gradient_clip = (
            None if gradient_clip is None else float(gradient_clip)
        )
        self.seed = None if seed is None else int(seed)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")

        self.network: REINFORCEPolicyNetwork | None = None
        self.optimizer: torch.optim.Optimizer | None = None

        self.observation_dim: int | None = None
        self.action_dim: int | None = None

        self.episode_observations: list[torch.Tensor] = []
        self.episode_actions: list[int] = []
        self.episode_rewards: list[float] = []
        self.episode_log_probabilities: list[float] = []

        self.update_count = 0

        self._generator = torch.Generator(device=self.device)

        if self.seed is not None:
            self._generator.manual_seed(self.seed)

        if observation_dim is not None or action_dim is not None:
            if observation_dim is None or action_dim is None:
                raise ValueError(
                    "observation_dim and action_dim must be provided together."
                )

            self.configure(observation_dim, action_dim)

    @staticmethod
    def _validate_probability(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    @staticmethod
    def _validate_positive_real(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number.")

    @staticmethod
    def _validate_positive_integer(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @property
    def is_configured(self) -> bool:
        return self.network is not None

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise RuntimeError(
                "REINFORCE is not configured. Call configure() first."
            )

    def configure(
        self,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Create the policy network and optimizer."""

        if self.is_configured:
            raise RuntimeError("REINFORCE is already configured.")

        self._validate_positive_integer("observation_dim", observation_dim)
        self._validate_positive_integer("action_dim", action_dim)

        cuda_devices = (
            list(range(torch.cuda.device_count()))
            if torch.cuda.is_available()
            else []
        )

        rng_context = (
            torch.random.fork_rng(devices=cuda_devices)
            if self.seed is not None
            else nullcontext()
        )

        with rng_context:
            if self.seed is not None:
                torch.manual_seed(self.seed)

            network = REINFORCEPolicyNetwork(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                hidden_dims=self.hidden_dims,
            ).to(self.device)

        optimizer = torch.optim.AdamW(
            network.parameters(),
            lr=self.learning_rate,
        )

        self.network = network
        self.optimizer = optimizer
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)

    def _prepare_observation(self, observation: Any) -> torch.Tensor:
        """Validate and copy a single observation."""

        self._require_configured()

        if isinstance(observation, torch.Tensor):
            if observation.dtype == torch.bool or observation.is_complex():
                raise TypeError("Observation must contain real numeric values.")

            tensor = observation.to(
                device=self.device,
                dtype=torch.float32,
            )
        else:
            try:
                tensor = torch.as_tensor(
                    observation,
                    device=self.device,
                    dtype=torch.float32,
                )
            except (TypeError, ValueError, RuntimeError) as error:
                raise TypeError(
                    "Observation must contain numerical values."
                ) from error

        if tensor.ndim != 1:
            raise ValueError("Observation must be one-dimensional.")

        if tensor.shape[0] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {tensor.shape[0]}."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError("Observation must contain finite values.")

        return tensor.detach().clone()

    def select_action(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> tuple[int, float]:
        """Select a discrete action and return its log probability."""

        self._require_configured()

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        assert self.network is not None

        state = self._prepare_observation(observation).unsqueeze(0)
        previous_training_mode = self.network.training

        try:
            self.network.eval()

            with torch.no_grad():
                actions, log_probabilities = self.network.act(
                    state,
                    deterministic=deterministic,
                    generator=self._generator,
                )
        finally:
            self.network.train(previous_training_mode)

        return (
            int(actions[0].item()),
            float(log_probabilities[0].item()),
        )

    def remember(
        self,
        observation: Any,
        action: Any,
        reward: Any,
        log_probability: Any | None = None,
    ) -> None:
        """Store one interaction from the current episode."""

        self._require_configured()

        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")

        action_value = int(action)

        if not 0 <= action_value < self.action_dim:
            raise ValueError(
                f"Action must be between 0 and {self.action_dim - 1}."
            )

        if isinstance(reward, bool) or not isinstance(reward, Real):
            raise TypeError("Reward must be a real number.")

        reward_value = float(reward)

        if not math.isfinite(reward_value):
            raise ValueError("Reward must be finite.")

        if log_probability is not None:
            if isinstance(log_probability, bool) or not isinstance(
                log_probability, Real
            ):
                raise TypeError("log_probability must be a real number.")

            log_probability = float(log_probability)

            if not math.isfinite(log_probability):
                raise ValueError("log_probability must be finite.")

        state = self._prepare_observation(observation)

        if self.episode_observations and (
            state.shape != self.episode_observations[0].shape
        ):
            raise ValueError("All episode observations must have the same shape.")

        if log_probability is None:
            assert self.network is not None

            with torch.no_grad():
                log_probability = self.network.evaluate_actions(
                    state.unsqueeze(0),
                    [action_value],
                )[0].item()

        self.episode_observations.append(state.cpu())
        self.episode_actions.append(action_value)
        self.episode_rewards.append(reward_value)
        self.episode_log_probabilities.append(float(log_probability))

    def compute_returns(self) -> torch.Tensor:
        """Calculate discounted returns for the current episode."""

        if not self.episode_rewards:
            raise RuntimeError("Cannot calculate returns for an empty episode.")

        returns = torch.zeros(
            len(self.episode_rewards),
            dtype=torch.float64,
        )

        discounted_return = 0.0

        for index in reversed(range(len(self.episode_rewards))):
            discounted_return = (
                self.episode_rewards[index]
                + self.gamma * discounted_return
            )

            if not math.isfinite(discounted_return):
                raise ValueError("REINFORCE produced non-finite returns.")

            if abs(discounted_return) > torch.finfo(torch.float32).max:
                raise ValueError("REINFORCE return exceeds float32 range.")

            returns[index] = discounted_return

        result = returns.to(dtype=torch.float32)

        if not torch.isfinite(result).all().item():
            raise ValueError("REINFORCE produced non-finite returns.")

        return result

    def update(self) -> dict[str, float] | None:
        """Update the policy using one complete episode."""

        self._require_configured()

        if not self.episode_rewards:
            return None

        assert self.network is not None
        assert self.optimizer is not None

        returns = self.compute_returns().to(self.device)

        if self.normalize_returns and returns.numel() > 1:
            standard_deviation = returns.std(unbiased=False)

            if standard_deviation.item() > 1e-8:
                returns = (returns - returns.mean()) / (
                    standard_deviation + 1e-8
                )

        observations = torch.stack(
            self.episode_observations
        ).to(self.device)

        actions = torch.tensor(
            self.episode_actions,
            dtype=torch.long,
            device=self.device,
        )

        totals = {
            "loss": 0.0,
            "mean_return": float(returns.mean().item()),
            "episode_length": float(len(self.episode_rewards)),
            "gradient_norm": 0.0,
        }

        rollback_model_state = copy.deepcopy(self.network.state_dict())
        rollback_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        rollback_generator_state = self._generator.get_state().clone()
        rollback_update_count = self.update_count
        rollback_training_mode = self.network.training

        try:
            self.network.train()

            log_probabilities = self.network.evaluate_actions(
                observations,
                actions,
            )

            loss = -(log_probabilities * returns.detach()).mean()

            if not torch.isfinite(loss).item():
                raise ValueError("REINFORCE produced a non-finite loss.")

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            gradients = [
                parameter.grad
                for parameter in self.network.parameters()
                if parameter.grad is not None
            ]

            if not gradients:
                raise RuntimeError("REINFORCE produced no gradients.")

            if not all(
                torch.isfinite(gradient).all().item()
                for gradient in gradients
            ):
                raise ValueError("REINFORCE produced non-finite gradients.")

            if self.gradient_clip is not None:
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.gradient_clip,
                )
            else:
                gradient_norm = torch.sqrt(
                    sum(
                        gradient.square().sum()
                        for gradient in gradients
                    )
                )

            if not torch.isfinite(gradient_norm).all().item():
                raise ValueError(
                    "REINFORCE produced a non-finite gradient norm."
                )

            self.optimizer.step()

            if not all(
                torch.isfinite(parameter).all().item()
                for parameter in self.network.parameters()
            ):
                raise ValueError(
                    "REINFORCE optimizer produced non-finite parameters."
                )

            if not all(
                torch.isfinite(value).all().item()
                for state in self.optimizer.state.values()
                for value in state.values()
                if torch.is_tensor(value)
            ):
                raise ValueError(
                    "REINFORCE produced non-finite optimizer state."
                )

            totals["loss"] = float(loss.detach().item())
            totals["gradient_norm"] = float(gradient_norm.detach().item())

            if not all(math.isfinite(value) for value in totals.values()):
                raise ValueError("REINFORCE produced non-finite metrics.")

            self.update_count += 1
            totals["updates"] = float(self.update_count)

            self.reset_episode()

            return totals

        except Exception:
            self.network.load_state_dict(rollback_model_state)
            self.optimizer.load_state_dict(rollback_optimizer_state)
            self._generator.set_state(rollback_generator_state)
            self.update_count = rollback_update_count
            self.network.train(rollback_training_mode)
            self.optimizer.zero_grad(set_to_none=True)
            raise

    def train_step(self) -> dict[str, float] | None:
        """Alias for update()."""

        return self.update()

    def reset_episode(self) -> None:
        """Clear the collected episode without updating the policy."""

        self.episode_observations.clear()
        self.episode_actions.clear()
        self.episode_rewards.clear()
        self.episode_log_probabilities.clear()
