"""Advantage Actor-Critic (A2C) reinforcement-learning algorithm."""

import copy
import math
from contextlib import nullcontext
from numbers import Integral, Real
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.a2c_buffer import A2CRolloutBuffer
from core.learning.reinforcement.a2c_network import A2CActorCritic


class A2C(BaseLearningAlgorithmInterface):
    """Synchronous, discrete-action Advantage Actor-Critic."""

    learning_algorithm_name = "a2c"

    def __init__(
        self,
        observation_dim: int | None = None,
        action_dim: int | None = None,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        hidden_dims: tuple[int, ...] = (128, 128),
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        gradient_clip: float | None = 0.5,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ) -> None:
        self._validate_positive_real("learning_rate", learning_rate)
        self._validate_probability("gamma", gamma)
        self._validate_nonnegative_real("value_coef", value_coef)
        self._validate_nonnegative_real("entropy_coef", entropy_coef)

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
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.gradient_clip = (
            None if gradient_clip is None else float(gradient_clip)
        )
        self.seed = None if seed is None else int(seed)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")

        self.network: A2CActorCritic | None = None
        self.optimizer: torch.optim.Optimizer | None = None

        self.observation_dim: int | None = None
        self.action_dim: int | None = None

        self.rollout_buffer = A2CRolloutBuffer()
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
    def _validate_nonnegative_real(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number.")

    @staticmethod
    def _validate_positive_integer(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @staticmethod
    def _validate_finite_real(name: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        result = float(value)

        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite.")

        return result

    @property
    def is_configured(self) -> bool:
        return self.network is not None

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise RuntimeError("A2C is not configured. Call configure() first.")

    def configure(
        self,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Create the actor-critic network and optimizer."""

        if self.is_configured:
            raise RuntimeError("A2C is already configured.")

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

            network = A2CActorCritic(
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
        """Validate and copy one observation."""

        self._require_configured()

        try:
            tensor = torch.as_tensor(
                observation,
                device=self.device,
            )
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "Observation must contain numerical values."
            ) from error

        if tensor.dtype == torch.bool or tensor.is_complex():
            raise TypeError("Observation must contain real numeric values.")

        tensor = tensor.to(dtype=torch.float32)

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
    ) -> tuple[int, float, float]:
        """Select an action and return its log probability and state value."""

        self._require_configured()

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        assert self.network is not None

        state = self._prepare_observation(observation).unsqueeze(0)
        previous_training_mode = self.network.training

        try:
            self.network.eval()

            with torch.no_grad():
                actions, log_probabilities, values = self.network.act(
                    state,
                    deterministic=deterministic,
                    generator=self._generator,
                )
        finally:
            self.network.train(previous_training_mode)

        return (
            int(actions[0].item()),
            float(log_probabilities[0].item()),
            float(values[0].item()),
        )

    def predict(
        self,
        observation: Any,
        deterministic: bool = True,
    ) -> int:
        """Return an action without storing a transition."""

        action, _, _ = self.select_action(
            observation,
            deterministic=deterministic,
        )
        return action

    def remember(
        self,
        observation: Any,
        action: Any,
        reward: Any,
        value: Any,
        log_probability: Any,
        next_observation: Any,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Store one transition and estimate its next-state value."""

        self._require_configured()

        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("Action must be an integer.")

        action = int(action)

        if not 0 <= action < self.action_dim:
            raise ValueError(
                f"Action must be between 0 and {self.action_dim - 1}."
            )

        reward = self._validate_finite_real("reward", reward)
        value = self._validate_finite_real("value", value)
        self._validate_finite_real("log_probability", log_probability)

        if not isinstance(terminated, bool) or not isinstance(truncated, bool):
            raise TypeError("terminated and truncated must be booleans.")

        if terminated and truncated:
            raise ValueError(
                "A transition cannot be both terminated and truncated."
            )

        state = self._prepare_observation(observation)
        next_state = self._prepare_observation(next_observation)

        if self.rollout_buffer.observations and (
            state.shape != self.rollout_buffer.observations[0].shape
        ):
            raise ValueError(
                "All observations in a rollout must have the same shape."
            )

        if state.shape != next_state.shape:
            raise ValueError(
                "Observation and next_observation shapes must match."
            )

        assert self.network is not None
        previous_training_mode = self.network.training

        try:
            self.network.eval()

            with torch.no_grad():
                _, next_value = self.network(next_state.unsqueeze(0))
                next_value = float(next_value[0].item())
        finally:
            self.network.train(previous_training_mode)

        self.rollout_buffer.add(
            observation=state.cpu(),
            action=action,
            reward=reward,
            value=value,
            next_value=next_value,
            terminated=terminated,
            truncated=truncated,
        )

    def update(self) -> dict[str, float] | None:
        """Perform one actor-critic update over the collected rollout."""

        self._require_configured()

        if len(self.rollout_buffer) == 0:
            return None

        assert self.network is not None
        assert self.optimizer is not None

        batch = self.rollout_buffer.get_batch()

        observations = batch["observations"].to(self.device)
        actions = batch["actions"].to(self.device)
        returns = self.rollout_buffer.compute_returns(
            self.gamma
        ).to(self.device)

        rollback_model_state = copy.deepcopy(self.network.state_dict())
        rollback_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        rollback_generator_state = self._generator.get_state().clone()
        rollback_update_count = self.update_count
        rollback_training_mode = self.network.training

        try:
            self.network.train()

            log_probabilities, values, entropy = (
                self.network.evaluate_actions(observations, actions)
            )

            advantages = returns - values.detach()

            policy_loss = -(
                log_probabilities * advantages
            ).mean()

            value_loss = F.mse_loss(values, returns)

            mean_entropy = entropy.mean()

            loss = (
                policy_loss
                + self.value_coef * value_loss
                - self.entropy_coef * mean_entropy
            )

            metrics_to_check = {
                "loss": loss,
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": mean_entropy,
                "advantages": advantages,
                "returns": returns,
            }

            for name, metric in metrics_to_check.items():
                if not torch.isfinite(metric).all().item():
                    raise ValueError(f"A2C produced non-finite {name}.")

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            gradients = [
                parameter.grad
                for parameter in self.network.parameters()
                if parameter.grad is not None
            ]

            if not gradients:
                raise RuntimeError("A2C produced no gradients.")

            if not all(
                torch.isfinite(gradient).all().item()
                for gradient in gradients
            ):
                raise ValueError("A2C produced non-finite gradients.")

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
                raise ValueError("A2C produced a non-finite gradient norm.")

            self.optimizer.step()

            if not all(
                torch.isfinite(value).all().item()
                for state in self.optimizer.state.values()
                for value in state.values()
                if torch.is_tensor(value)
            ):
                raise ValueError("A2C produced non-finite optimizer state.")

            if not all(
                torch.isfinite(parameter).all().item()
                for parameter in self.network.parameters()
            ):
                raise ValueError(
                    "A2C optimizer step produced non-finite parameters."
                )

            totals = {
                "loss": float(loss.detach().item()),
                "policy_loss": float(policy_loss.detach().item()),
                "value_loss": float(value_loss.detach().item()),
                "entropy": float(mean_entropy.detach().item()),
                "mean_advantage": float(advantages.mean().item()),
                "mean_return": float(returns.mean().item()),
                "gradient_norm": float(gradient_norm.detach().item()),
                "transitions": float(len(self.rollout_buffer)),
            }

            if not all(math.isfinite(value) for value in totals.values()):
                raise ValueError("A2C produced non-finite metrics.")

            self.update_count += 1
            totals["updates"] = float(self.update_count)

            self.network.train(rollback_training_mode)
            self.rollout_buffer.reset()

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
        """Alias for update(), matching Agron's training conventions."""

        return self.update()

    def reset_rollout(self) -> None:
        """Clear collected transitions without updating the network."""

        self.rollout_buffer.reset()
