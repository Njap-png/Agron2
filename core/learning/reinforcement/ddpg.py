"""Deep Deterministic Policy Gradient reinforcement-learning algorithm."""

import copy
import math
from contextlib import nullcontext
from numbers import Integral, Real
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.ddpg_network import DDPGActor, DDPGCritic
from core.learning.reinforcement.replay_buffer import ExperienceReplayBuffer
from core.learning.reinforcement.transitions import Transition


class DDPG(BaseLearningAlgorithmInterface):
    """Off-policy actor-critic algorithm for continuous action spaces."""

    learning_algorithm_name = "ddpg"

    def __init__(
        self,
        observation_dim: int | None = None,
        action_dim: int | None = None,
        action_low: Any = -1.0,
        action_high: Any = 1.0,
        actor_learning_rate: float = 3e-4,
        critic_learning_rate: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        noise_std: float = 0.1,
        replay_capacity: int = 100000,
        batch_size: int = 64,
        hidden_dims: tuple[int, ...] = (128, 128),
        gradient_clip: float | None = 10.0,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ) -> None:
        self._validate_positive_real("actor_learning_rate", actor_learning_rate)
        self._validate_positive_real("critic_learning_rate", critic_learning_rate)
        self._validate_probability("gamma", gamma)
        self._validate_positive_real("tau", tau)

        if tau > 1:
            raise ValueError("tau must not exceed 1.")

        self._validate_nonnegative_real("noise_std", noise_std)
        self._validate_positive_integer("replay_capacity", replay_capacity)
        self._validate_positive_integer("batch_size", batch_size)

        if not isinstance(hidden_dims, tuple) or not hidden_dims:
            raise ValueError("hidden_dims must be a non-empty tuple.")

        for dimension in hidden_dims:
            self._validate_positive_integer("hidden dimension", dimension)

        if gradient_clip is not None:
            self._validate_positive_real("gradient_clip", gradient_clip)

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise TypeError("seed must be an integer or None.")

        self.actor_learning_rate = float(actor_learning_rate)
        self.critic_learning_rate = float(critic_learning_rate)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.noise_std = float(noise_std)
        self.batch_size = int(batch_size)
        self.replay_capacity = int(replay_capacity)
        self.hidden_dims = tuple(int(item) for item in hidden_dims)
        self.gradient_clip = (
            None if gradient_clip is None else float(gradient_clip)
        )
        self.seed = None if seed is None else int(seed)

        self._action_low = action_low
        self._action_high = action_high

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")

        self.replay_buffer = ExperienceReplayBuffer(
            capacity=self.replay_capacity,
            seed=self.seed,
        )

        self.actor: DDPGActor | None = None
        self.critic: DDPGCritic | None = None
        self.target_actor: DDPGActor | None = None
        self.target_critic: DDPGCritic | None = None

        self.actor_optimizer: torch.optim.Optimizer | None = None
        self.critic_optimizer: torch.optim.Optimizer | None = None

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
            raise ValueError(
                f"{name} must be a finite non-negative number."
            )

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
        """Return whether all four networks have been initialized."""

        return self.actor is not None

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise RuntimeError("DDPG is not configured. Call configure() first.")

    def configure(
        self,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Create online and target networks with separate optimizers."""

        if self.is_configured:
            raise RuntimeError("DDPG is already configured.")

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

            actor = DDPGActor(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                action_low=self._action_low,
                action_high=self._action_high,
                hidden_dims=self.hidden_dims,
            ).to(self.device)

            critic = DDPGCritic(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                hidden_dims=self.hidden_dims,
            ).to(self.device)

        target_actor = copy.deepcopy(actor)
        target_critic = copy.deepcopy(critic)

        target_actor.eval()
        target_critic.eval()

        for network in (target_actor, target_critic):
            for parameter in network.parameters():
                parameter.requires_grad_(False)

        actor_optimizer = torch.optim.Adam(
            actor.parameters(),
            lr=self.actor_learning_rate,
        )
        critic_optimizer = torch.optim.Adam(
            critic.parameters(),
            lr=self.critic_learning_rate,
        )

        self.actor = actor
        self.critic = critic
        self.target_actor = target_actor
        self.target_critic = target_critic
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)

    def _prepare_observation(self, observation: Any) -> torch.Tensor:
        """Validate and copy one observation onto the configured device."""

        self._require_configured()

        try:
            tensor = torch.as_tensor(observation, device=self.device)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError("Observation must contain numerical values.") from error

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

    def _prepare_action(self, action: Any) -> torch.Tensor:
        """Validate one continuous action and enforce configured bounds."""

        self._require_configured()

        try:
            tensor = torch.as_tensor(action, device=self.device)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError("Action must contain numerical values.") from error

        if tensor.dtype == torch.bool or tensor.is_complex():
            raise TypeError("Action must contain real numeric values.")

        tensor = tensor.to(dtype=torch.float32)

        if tensor.ndim != 1 or tensor.shape[0] != self.action_dim:
            raise ValueError(
                f"Action must have shape [{self.action_dim}]."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError("Action must contain finite values.")

        assert self.actor is not None

        if torch.any(tensor < self.actor.action_low).item() or torch.any(
            tensor > self.actor.action_high
        ).item():
            raise ValueError("Action is outside the configured action bounds.")

        return tensor.detach().clone()

    def select_action(
        self,
        observation: Any,
        explore: bool = True,
        noise_std: float | None = None,
    ) -> list[float]:
        """Select a bounded deterministic action with optional Gaussian noise."""

        self._require_configured()

        if not isinstance(explore, bool):
            raise TypeError("explore must be a boolean.")

        if noise_std is None:
            noise_std = self.noise_std
        else:
            self._validate_nonnegative_real("noise_std", noise_std)

        assert self.actor is not None

        state = self._prepare_observation(observation).unsqueeze(0)
        previous_training_mode = self.actor.training

        try:
            self.actor.eval()

            with torch.no_grad():
                action = self.actor(state).squeeze(0)

                if explore and noise_std > 0:
                    noise = torch.randn(
                        action.shape,
                        generator=self._generator,
                        device=self.device,
                        dtype=action.dtype,
                    ) * float(noise_std)

                    action = action + noise

                action = torch.maximum(
                    torch.minimum(action, self.actor.action_high),
                    self.actor.action_low,
                )
        finally:
            self.actor.train(previous_training_mode)

        if not torch.isfinite(action).all().item():
            raise ValueError("DDPG produced a non-finite action.")

        return action.detach().cpu().tolist()

    def choose_action(
        self,
        observation: Any,
        explore: bool = True,
    ) -> list[float]:
        """Compatibility alias for select_action()."""

        return self.select_action(observation, explore=explore)

    def predict(self, observation: Any) -> list[float]:
        """Return a deterministic action without exploration noise."""

        return self.select_action(observation, explore=False)

    def remember(
        self,
        state: Any,
        action: Any,
        reward: Any,
        next_state: Any,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Validate and store one continuous-action transition."""

        self._require_configured()

        if not isinstance(terminated, bool) or not isinstance(truncated, bool):
            raise TypeError("terminated and truncated must be booleans.")

        if terminated and truncated:
            raise ValueError(
                "A transition cannot be both terminated and truncated."
            )

        reward = self._validate_finite_real("reward", reward)

        state_tensor = self._prepare_observation(state)
        action_tensor = self._prepare_action(action)
        next_state_tensor = self._prepare_observation(next_state)

        transition = Transition(
            state=state_tensor.cpu(),
            action=action_tensor.cpu(),
            reward=reward,
            next_state=next_state_tensor.cpu(),
            terminated=terminated,
            truncated=truncated,
        )

        self.replay_buffer.add(transition)

    @torch.no_grad()
    def soft_update_targets(self, tau: float | None = None) -> None:
        """Move target parameters toward online parameters using Polyak averaging."""

        self._require_configured()

        if tau is None:
            tau = self.tau
        else:
            self._validate_positive_real("tau", tau)
            if tau > 1:
                raise ValueError("tau must not exceed 1.")

        assert self.actor is not None
        assert self.critic is not None
        assert self.target_actor is not None
        assert self.target_critic is not None

        for target, online in (
            (self.target_actor, self.actor),
            (self.target_critic, self.critic),
        ):
            for target_parameter, online_parameter in zip(
                target.parameters(),
                online.parameters(),
            ):
                target_parameter.lerp_(online_parameter, float(tau))

            for target_buffer, online_buffer in zip(
                target.buffers(),
                online.buffers(),
            ):
                target_buffer.copy_(online_buffer)

    def train_step(
        self,
        batch_size: int | None = None,
    ) -> dict[str, float] | None:
        """Perform one DDPG update using a uniformly sampled replay batch."""

        self._require_configured()

        if batch_size is None:
            batch_size = self.batch_size
        else:
            self._validate_positive_integer("batch_size", batch_size)

        if len(self.replay_buffer) < batch_size:
            return None

        assert self.actor is not None
        assert self.critic is not None
        assert self.target_actor is not None
        assert self.target_critic is not None
        assert self.actor_optimizer is not None
        assert self.critic_optimizer is not None

        transitions = self.replay_buffer.sample(int(batch_size))

        states = torch.stack([item.state for item in transitions]).to(self.device)
        actions = torch.stack([item.action for item in transitions]).to(self.device)
        rewards = torch.tensor(
            [item.reward for item in transitions],
            dtype=torch.float32,
            device=self.device,
        )
        next_states = torch.stack(
            [item.next_state for item in transitions]
        ).to(self.device)
        terminated = torch.tensor(
            [item.terminated for item in transitions],
            dtype=torch.float32,
            device=self.device,
        )

        networks = (
            self.actor,
            self.critic,
            self.target_actor,
            self.target_critic,
        )
        previous_modes = [network.training for network in networks]

        rollback_states = [
            copy.deepcopy(network.state_dict())
            for network in networks
        ]
        rollback_actor_optimizer = copy.deepcopy(
            self.actor_optimizer.state_dict()
        )
        rollback_critic_optimizer = copy.deepcopy(
            self.critic_optimizer.state_dict()
        )
        rollback_update_count = self.update_count

        try:
            self.actor.train()
            self.critic.train()
            self.target_actor.eval()
            self.target_critic.eval()

            # Target calculation: truncation does not suppress bootstrapping.
            with torch.no_grad():
                next_actions = self.target_actor(next_states)
                next_q_values = self.target_critic(
                    next_states,
                    next_actions,
                )

                target_q_values = (
                    rewards
                    + self.gamma
                    * (1.0 - terminated)
                    * next_q_values
                )

            predicted_q_values = self.critic(states, actions)
            critic_loss = F.mse_loss(
                predicted_q_values,
                target_q_values,
            )

            if not torch.isfinite(critic_loss).item():
                raise ValueError("DDPG produced a non-finite critic loss.")

            self.critic_optimizer.zero_grad(set_to_none=True)
            self.actor_optimizer.zero_grad(set_to_none=True)

            critic_loss.backward()

            critic_gradients = [
                parameter.grad
                for parameter in self.critic.parameters()
                if parameter.grad is not None
            ]

            if not critic_gradients:
                raise RuntimeError("DDPG critic produced no gradients.")

            if not all(
                torch.isfinite(gradient).all().item()
                for gradient in critic_gradients
            ):
                raise ValueError("DDPG critic produced non-finite gradients.")

            if self.gradient_clip is not None:
                critic_gradient_norm = nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.gradient_clip,
                )
            else:
                critic_gradient_norm = torch.sqrt(
                    sum(gradient.square().sum() for gradient in critic_gradients)
                )

            if not torch.isfinite(critic_gradient_norm).item():
                raise ValueError("DDPG critic gradient norm is non-finite.")

            self.critic_optimizer.step()

            # Freeze critic parameters while preserving gradients through Q
            # with respect to the actor's actions.
            critic_gradient_states = [
                parameter.requires_grad
                for parameter in self.critic.parameters()
            ]

            for parameter in self.critic.parameters():
                parameter.requires_grad_(False)

            try:
                predicted_actions = self.actor(states)
                actor_loss = -self.critic(
                    states,
                    predicted_actions,
                ).mean()

                if not torch.isfinite(actor_loss).item():
                    raise ValueError("DDPG produced a non-finite actor loss.")

                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
            finally:
                for parameter, requires_grad in zip(
                    self.critic.parameters(),
                    critic_gradient_states,
                ):
                    parameter.requires_grad_(requires_grad)

            actor_gradients = [
                parameter.grad
                for parameter in self.actor.parameters()
                if parameter.grad is not None
            ]

            if not actor_gradients:
                raise RuntimeError("DDPG actor produced no gradients.")

            if not all(
                torch.isfinite(gradient).all().item()
                for gradient in actor_gradients
            ):
                raise ValueError("DDPG actor produced non-finite gradients.")

            if self.gradient_clip is not None:
                actor_gradient_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.gradient_clip,
                )
            else:
                actor_gradient_norm = torch.sqrt(
                    sum(gradient.square().sum() for gradient in actor_gradients)
                )

            if not torch.isfinite(actor_gradient_norm).item():
                raise ValueError("DDPG actor gradient norm is non-finite.")

            self.actor_optimizer.step()

            for optimizer in (
                self.actor_optimizer,
                self.critic_optimizer,
            ):
                for state in optimizer.state.values():
                    for value in state.values():
                        if torch.is_tensor(value) and not torch.isfinite(value).all().item():
                            raise ValueError("DDPG optimizer produced non-finite state.")

            for network in networks:
                if not all(
                    torch.isfinite(parameter).all().item()
                    for parameter in network.parameters()
                ):
                    raise ValueError("DDPG produced non-finite network parameters.")

            self.soft_update_targets()

            self.update_count += 1

            metrics = {
                "actor_loss": float(actor_loss.detach().item()),
                "critic_loss": float(critic_loss.detach().item()),
                "mean_q": float(predicted_q_values.detach().mean().item()),
                "mean_target_q": float(target_q_values.mean().item()),
                "actor_gradient_norm": float(actor_gradient_norm.detach().item()),
                "critic_gradient_norm": float(critic_gradient_norm.detach().item()),
                "transitions": float(batch_size),
                "updates": float(self.update_count),
            }

            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError("DDPG produced non-finite metrics.")

            return metrics

        except Exception:
            for network, state in zip(networks, rollback_states):
                network.load_state_dict(state)

            self.actor_optimizer.load_state_dict(rollback_actor_optimizer)
            self.critic_optimizer.load_state_dict(rollback_critic_optimizer)
            self.update_count = rollback_update_count

            self.actor_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)
            raise

        finally:
            for network, training_mode in zip(networks, previous_modes):
                network.train(training_mode)

    def update(
        self,
        batch_size: int | None = None,
    ) -> dict[str, float] | None:
        """Alias for train_step()."""

        return self.train_step(batch_size=batch_size)
