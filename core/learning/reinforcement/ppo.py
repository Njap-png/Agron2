"""Proximal Policy Optimization reinforcement learning algorithm."""

import copy
import math
from contextlib import nullcontext
from numbers import Integral, Real
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.ppo_buffer import PPORolloutBuffer
from core.learning.reinforcement.ppo_network import PPOActorCritic


class PPO(BaseLearningAlgorithmInterface):
    """
    Proximal Policy Optimization with clipped policy updates and GAE.

    Supports discrete and continuous action spaces.
    """

    learning_algorithm_name = "ppo"

    def __init__(
        self,
        observation_dim: int | None = None,
        action_dim: int | None = None,
        continuous: bool = False,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        update_epochs: int = 10,
        minibatch_size: int = 64,
        gradient_clip: float | None = 0.5,
        hidden_dims: tuple[int, ...] = (128, 128),
        normalize_advantages: bool = True,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ) -> None:
        self._validate_positive_real("learning_rate", learning_rate)
        self._validate_probability("gamma", gamma)
        self._validate_probability("gae_lambda", gae_lambda)
        self._validate_positive_real("clip_epsilon", clip_epsilon)
        self._validate_nonnegative_real("value_coef", value_coef)
        self._validate_nonnegative_real("entropy_coef", entropy_coef)
        self._validate_positive_integer("update_epochs", update_epochs)
        self._validate_positive_integer("minibatch_size", minibatch_size)

        if gradient_clip is not None:
            self._validate_positive_real("gradient_clip", gradient_clip)

        if not isinstance(continuous, bool):
            raise TypeError("continuous must be a boolean.")

        if not isinstance(normalize_advantages, bool):
            raise TypeError("normalize_advantages must be a boolean.")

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
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.update_epochs = int(update_epochs)
        self.minibatch_size = int(minibatch_size)
        self.gradient_clip = (
            None if gradient_clip is None else float(gradient_clip)
        )
        self.hidden_dims = tuple(int(item) for item in hidden_dims)
        self.continuous = continuous
        self.normalize_advantages = normalize_advantages
        self.seed = None if seed is None else int(seed)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")

        self.network: PPOActorCritic | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.rollout_buffer = PPORolloutBuffer(
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        self.observation_dim: int | None = None
        self.action_dim: int | None = None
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
    def _validate_probability(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    @staticmethod
    def _validate_positive_real(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number.")

    @staticmethod
    def _validate_nonnegative_real(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(
                f"{name} must be a finite non-negative number."
            )

    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @property
    def is_configured(self) -> bool:
        """Return whether the actor-critic network is configured."""

        return self.network is not None

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise RuntimeError(
                "PPO is not configured. Call configure() first."
            )

    def configure(
        self,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Create the actor-critic network and optimizer."""

        if self.is_configured:
            raise RuntimeError("PPO is already configured.")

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

            network = PPOActorCritic(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                continuous=self.continuous,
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
        """Convert and validate one observation."""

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

        if tensor.dtype == torch.bool:
            raise TypeError("Observation values must not be booleans.")

        if tensor.is_complex():
            raise TypeError("Observation values must be real numbers.")

        tensor = tensor.to(dtype=torch.float32)

        if tensor.ndim != 1:
            raise ValueError("Observation must be one-dimensional.")

        if tensor.shape[0] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {tensor.shape[0]}."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError("Observation values must be finite.")

        return tensor.detach().clone()

    def select_action(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> tuple[int | list[float], float, float]:
        """
        Select an action and return its log probability and value.

        Discrete actions are returned as integers.
        Continuous actions are returned as lists of floats.
        """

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

        action = actions[0].detach().cpu()

        if self.continuous:
            selected_action: int | list[float] = action.tolist()
        else:
            selected_action = int(action.item())

        return (
            selected_action,
            float(log_probabilities[0].item()),
            float(values[0].item()),
        )

    def _prepare_action(self, action: Any) -> int | torch.Tensor:
        """Validate and normalize an action for the configured action space."""

        if self.continuous:
            try:
                action_tensor = torch.as_tensor(action)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise TypeError(
                    "Continuous actions must be a one-dimensional numeric sequence."
                ) from exc

            if action_tensor.ndim != 1:
                raise ValueError("Continuous actions must be one-dimensional.")

            if action_tensor.shape[0] != self.action_dim:
                raise ValueError(
                    f"Continuous actions must contain exactly {self.action_dim} values."
                )

            if action_tensor.dtype == torch.bool or action_tensor.is_complex():
                raise TypeError(
                    "Continuous actions must contain real numeric values, not booleans or complex numbers."
                )

            action_tensor = action_tensor.to(dtype=torch.float32)

            if not torch.isfinite(action_tensor).all():
                raise ValueError("Continuous actions must contain only finite values.")

            return action_tensor.detach().cpu()

        if isinstance(action, torch.Tensor):
            if action.ndim != 0:
                raise ValueError("Discrete actions must be scalar integers.")

            if (
                action.dtype == torch.bool
                or action.is_floating_point()
                or action.is_complex()
            ):
                raise TypeError(
                    "Discrete actions must be integers, not floats or booleans."
                )

            action_value = int(action.item())
        else:
            if isinstance(action, bool) or not isinstance(action, Integral):
                raise TypeError("Discrete actions must be integer values.")
            action_value = int(action)

        if not 0 <= action_value < self.action_dim:
            raise ValueError(
                f"Discrete action must be between 0 and {self.action_dim - 1}."
            )

        return action_value

    def remember(
        self,
        observation: Any,
        action: Any,
        reward: float,
        log_probability: float,
        value: float,
        next_observation: Any,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """
        Store a transition and calculate its next-state value.

        For truncated transitions, next_observation must be the final
        observation before the environment reset.
        """

        self._require_configured()

        assert self.network is not None

        state = self._prepare_observation(observation)
        prepared_action = self._prepare_action(action)
        next_state = self._prepare_observation(next_observation)

        (
            reward,
            value,
            log_probability,
            terminated,
            truncated,
        ) = self.rollout_buffer.validate_transition_metadata(
            reward,
            value,
            log_probability,
            terminated,
            truncated,
        )

        previous_training_mode = self.network.training

        try:
            self.network.eval()

            with torch.no_grad():
                _, next_values = self.network(next_state.unsqueeze(0))
        finally:
            self.network.train(previous_training_mode)

        self.rollout_buffer.add(
            observation=state,
            action=prepared_action,
            reward=reward,
            value=value,
            log_probability=log_probability,
            next_value=float(next_values[0].item()),
            terminated=terminated,
            truncated=truncated,
        )

    def update(self) -> dict[str, float] | None:
        """
        Optimize the actor and critic using the collected rollout.

        Returns None when no experience has been collected.
        """

        self._require_configured()

        if not self.rollout_buffer:
            return None

        assert self.network is not None
        assert self.optimizer is not None

        batch = self.rollout_buffer.get_batch()

        observations = batch["observations"].to(self.device)
        actions = batch["actions"].to(self.device)
        old_log_probabilities = batch[
            "old_log_probabilities"
        ].to(self.device)
        advantages = batch["advantages"].to(self.device)
        returns = batch["returns"].to(self.device)

        if self.normalize_advantages and advantages.numel() > 1:
            advantages = (
                advantages - advantages.mean()
            ) / (advantages.std(unbiased=False) + 1e-8)

        sample_count = observations.shape[0]
        minibatch_size = min(self.minibatch_size, sample_count)

        totals = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "gradient_norm": 0.0,
        }

        minibatch_count = 0
        rollback_model_state = copy.deepcopy(self.network.state_dict())
        rollback_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        rollback_generator_state = self._generator.get_state().clone()
        rollback_training_mode = self.network.training
        rollback_update_count = self.update_count

        try:
            self.network.train()

            for _ in range(self.update_epochs):
                permutation = torch.randperm(
                    sample_count,
                    generator=self._generator,
                    device=self.device,
                )

                for start in range(0, sample_count, minibatch_size):
                    indices = permutation[start:start + minibatch_size]

                    mini_observations = observations[indices]
                    mini_actions = actions[indices]
                    mini_old_log_probabilities = old_log_probabilities[indices]
                    mini_advantages = advantages[indices]
                    mini_returns = returns[indices]

                    new_log_probabilities, predicted_values, entropy = (
                        self.network.evaluate_actions(
                            mini_observations,
                            mini_actions,
                        )
                    )

                    log_ratio = (
                        new_log_probabilities - mini_old_log_probabilities
                    )
                    ratio = torch.exp(log_ratio)

                    unclipped_objective = ratio * mini_advantages
                    clipped_ratio = torch.clamp(
                        ratio,
                        1.0 - self.clip_epsilon,
                        1.0 + self.clip_epsilon,
                    )
                    clipped_objective = clipped_ratio * mini_advantages

                    policy_loss = -torch.minimum(
                        unclipped_objective,
                        clipped_objective,
                    ).mean()

                    value_loss = F.mse_loss(
                        predicted_values,
                        mini_returns,
                    )

                    mean_entropy = entropy.mean()

                    loss = (
                        policy_loss
                        + self.value_coef * value_loss
                        - self.entropy_coef * mean_entropy
                    )

                    if not torch.isfinite(loss).item():
                        self.optimizer.zero_grad(set_to_none=True)
                        raise ValueError("PPO produced a non-finite loss.")

                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()

                    gradients = [
                        parameter.grad
                        for parameter in self.network.parameters()
                        if parameter.grad is not None
                    ]

                    if not gradients:
                        self.optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError("PPO produced no gradients.")

                    if not all(
                        torch.isfinite(gradient).all().item()
                        for gradient in gradients
                    ):
                        self.optimizer.zero_grad(set_to_none=True)
                        raise ValueError("PPO produced non-finite gradients.")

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
                        self.optimizer.zero_grad(set_to_none=True)
                        raise ValueError("PPO produced a non-finite gradient norm.")

                    self.optimizer.step()

                    if not all(
                        torch.isfinite(value).all().item()
                        for state in self.optimizer.state.values()
                        for value in state.values()
                        if torch.is_tensor(value)
                    ):
                        self.optimizer.zero_grad(set_to_none=True)
                        raise ValueError(
                            "PPO produced non-finite optimizer state."
                        )

                    if not all(
                        torch.isfinite(parameter).all().item()
                        for parameter in self.network.parameters()
                    ):
                        self.optimizer.zero_grad(set_to_none=True)
                        raise ValueError(
                            "PPO optimizer step produced non-finite parameters."
                        )

                    with torch.no_grad():
                        approximate_kl = (
                            (ratio - 1.0) - log_ratio
                        ).mean()

                        clip_fraction = (
                            (ratio - 1.0).abs() > self.clip_epsilon
                        ).float().mean()

                    minibatch_metrics = {
                        "loss": loss.detach(),
                        "policy_loss": policy_loss.detach(),
                        "value_loss": value_loss.detach(),
                        "entropy": mean_entropy.detach(),
                        "approx_kl": approximate_kl.detach(),
                        "clip_fraction": clip_fraction.detach(),
                        "gradient_norm": gradient_norm.detach(),
                    }

                    for name, metric in minibatch_metrics.items():
                        if not torch.isfinite(metric).all().item():
                            raise ValueError(
                                f"PPO produced a non-finite metric: {name}."
                            )

                        totals[name] += float(metric.item())

                    minibatch_count += 1

            for name in totals:
                totals[name] /= minibatch_count

                if not math.isfinite(totals[name]):
                    raise ValueError(
                        f"PPO produced a non-finite accumulated metric: {name}."
                    )

            self.update_count += 1
            totals["updates"] = float(self.update_count)
            totals["minibatches"] = float(minibatch_count)

            self.rollout_buffer.clear()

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
        """Clear collected experience without updating the network."""

        self.rollout_buffer.clear()
