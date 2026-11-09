"""Soft Actor-Critic reinforcement-learning algorithm."""

import copy
import math
from contextlib import nullcontext
from numbers import Real, Integral
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.replay_buffer import ExperienceReplayBuffer
from core.learning.reinforcement.sac_network import SACActor, SACCritic
from core.learning.reinforcement.transitions import Transition


class SAC(BaseLearningAlgorithmInterface):
    """Off-policy maximum-entropy actor-critic for continuous action spaces."""

    learning_algorithm_name = "sac"

    def __init__(
        self,
        observation_dim: int | None = None,
        action_dim: int | None = None,
        action_low: Any = -1.0,
        action_high: Any = 1.0,
        actor_learning_rate: float = 3e-4,
        critic_learning_rate: float = 3e-4,
        alpha_learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        initial_alpha: float = 0.2,
        target_entropy: float | None = None,
        automatic_entropy_tuning: bool = True,
        replay_capacity: int = 100000,
        batch_size: int = 64,
        hidden_dims: tuple[int, ...] = (128, 128),
        gradient_clip: float | None = 10.0,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ) -> None:
        self._validate_positive_real("actor_learning_rate", actor_learning_rate)
        self._validate_positive_real("critic_learning_rate", critic_learning_rate)
        self._validate_positive_real("alpha_learning_rate", alpha_learning_rate)
        self._validate_probability("gamma", gamma)
        self._validate_positive_real("tau", tau)

        if tau > 1:
            raise ValueError("tau must not exceed 1.")

        self._validate_positive_real("initial_alpha", initial_alpha)

        if target_entropy is not None:
            self._validate_finite_real("target_entropy", target_entropy)

        if not isinstance(automatic_entropy_tuning, bool):
            raise TypeError("automatic_entropy_tuning must be a boolean.")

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
        self.alpha_learning_rate = float(alpha_learning_rate)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.initial_alpha = float(initial_alpha)
        self.target_entropy = target_entropy
        self.automatic_entropy_tuning = automatic_entropy_tuning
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

        self.actor: SACActor | None = None
        self.critic1: SACCritic | None = None
        self.critic2: SACCritic | None = None
        self.target_critic1: SACCritic | None = None
        self.target_critic2: SACCritic | None = None

        self.actor_optimizer: torch.optim.Optimizer | None = None
        self.critic1_optimizer: torch.optim.Optimizer | None = None
        self.critic2_optimizer: torch.optim.Optimizer | None = None
        self.alpha_optimizer: torch.optim.Optimizer | None = None

        self.log_alpha: nn.Parameter | None = None
        self._fixed_alpha = self.initial_alpha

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
        """Return whether the actor and both critics are initialized."""

        return self.actor is not None

    @property
    def alpha(self) -> float:
        """Return the current positive entropy temperature."""

        if self.log_alpha is None:
            return self._fixed_alpha

        return float(self.log_alpha.detach().exp().item())

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise RuntimeError("SAC is not configured. Call configure() first.")

    def configure(
        self,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Create actor, twin critics, target critics, and optimizers."""

        if self.is_configured:
            raise RuntimeError("SAC is already configured.")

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

            actor = SACActor(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                action_low=self._action_low,
                action_high=self._action_high,
                hidden_dims=self.hidden_dims,
            ).to(self.device)

            critic1 = SACCritic(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                hidden_dims=self.hidden_dims,
            ).to(self.device)

            critic2 = SACCritic(
                observation_dim=int(observation_dim),
                action_dim=int(action_dim),
                hidden_dims=self.hidden_dims,
            ).to(self.device)

        target_critic1 = copy.deepcopy(critic1)
        target_critic2 = copy.deepcopy(critic2)

        for target in (target_critic1, target_critic2):
            target.eval()
            for parameter in target.parameters():
                parameter.requires_grad_(False)

        log_alpha = None
        alpha_optimizer = None

        if self.automatic_entropy_tuning:
            log_alpha = nn.Parameter(
                torch.tensor(
                    math.log(self.initial_alpha),
                    dtype=torch.float32,
                    device=self.device,
                )
            )
            alpha_optimizer = torch.optim.Adam(
                [log_alpha],
                lr=self.alpha_learning_rate,
            )

        self.actor = actor
        self.critic1 = critic1
        self.critic2 = critic2
        self.target_critic1 = target_critic1
        self.target_critic2 = target_critic2

        self.actor_optimizer = torch.optim.Adam(
            actor.parameters(),
            lr=self.actor_learning_rate,
        )
        self.critic1_optimizer = torch.optim.Adam(
            critic1.parameters(),
            lr=self.critic_learning_rate,
        )
        self.critic2_optimizer = torch.optim.Adam(
            critic2.parameters(),
            lr=self.critic_learning_rate,
        )

        self.log_alpha = log_alpha
        self.alpha_optimizer = alpha_optimizer
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)

        if self.target_entropy is None:
            self.target_entropy = -float(action_dim)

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
            raise ValueError(f"Action must have shape [{self.action_dim}].")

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
    ) -> list[float]:
        """Select a stochastic action or deterministic policy action."""

        self._require_configured()

        if not isinstance(explore, bool):
            raise TypeError("explore must be a boolean.")

        assert self.actor is not None

        state = self._prepare_observation(observation).unsqueeze(0)
        previous_mode = self.actor.training

        try:
            self.actor.eval()
            with torch.no_grad():
                action, _ = self.actor.sample(
                    state,
                    deterministic=not explore,
                    with_log_prob=False,
                )
                action = action.squeeze(0)
        finally:
            self.actor.train(previous_mode)

        if not torch.isfinite(action).all().item():
            raise ValueError("SAC produced a non-finite action.")

        return action.detach().cpu().tolist()

    def choose_action(
        self,
        observation: Any,
        explore: bool = True,
    ) -> list[float]:
        """Compatibility alias for select_action()."""

        return self.select_action(observation, explore=explore)

    def predict(self, observation: Any) -> list[float]:
        """Return a deterministic policy action."""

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

        transition = Transition(
            state=self._prepare_observation(state).cpu(),
            action=self._prepare_action(action).cpu(),
            reward=reward,
            next_state=self._prepare_observation(next_state).cpu(),
            terminated=terminated,
            truncated=truncated,
        )

        self.replay_buffer.add(transition)

    @torch.no_grad()
    def soft_update_targets(self, tau: float | None = None) -> None:
        """Polyak-average both target critics toward their online critics."""

        self._require_configured()

        if tau is None:
            tau = self.tau
        else:
            self._validate_positive_real("tau", tau)
            if tau > 1:
                raise ValueError("tau must not exceed 1.")

        assert self.critic1 is not None
        assert self.critic2 is not None
        assert self.target_critic1 is not None
        assert self.target_critic2 is not None

        for target, online in (
            (self.target_critic1, self.critic1),
            (self.target_critic2, self.critic2),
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
        """Perform one SAC update using a uniformly sampled replay batch."""

        self._require_configured()

        if batch_size is None:
            batch_size = self.batch_size
        else:
            self._validate_positive_integer("batch_size", batch_size)

        if len(self.replay_buffer) < batch_size:
            return None

        assert self.actor is not None
        assert self.critic1 is not None
        assert self.critic2 is not None
        assert self.target_critic1 is not None
        assert self.target_critic2 is not None
        assert self.actor_optimizer is not None
        assert self.critic1_optimizer is not None
        assert self.critic2_optimizer is not None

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
            self.critic1,
            self.critic2,
            self.target_critic1,
            self.target_critic2,
        )
        previous_modes = [network.training for network in networks]

        rollback_networks = [
            copy.deepcopy(network.state_dict()) for network in networks
        ]
        optimizers = [
            self.actor_optimizer,
            self.critic1_optimizer,
            self.critic2_optimizer,
        ]
        rollback_optimizers = [
            copy.deepcopy(optimizer.state_dict()) for optimizer in optimizers
        ]

        rollback_log_alpha = (
            None if self.log_alpha is None else self.log_alpha.detach().clone()
        )
        rollback_alpha_optimizer = (
            None
            if self.alpha_optimizer is None
            else copy.deepcopy(self.alpha_optimizer.state_dict())
        )
        rollback_update_count = self.update_count

        try:
            self.actor.train()
            self.critic1.train()
            self.critic2.train()
            self.target_critic1.eval()
            self.target_critic2.eval()

            alpha = self.log_alpha.detach().exp() if self.log_alpha is not None else torch.tensor(
                self._fixed_alpha,
                dtype=torch.float32,
                device=self.device,
            )

            # Target critics use the minimum entropy-adjusted target Q-value.
            with torch.no_grad():
                next_actions, next_log_prob = self.actor.sample(next_states)
                assert next_log_prob is not None

                next_q1 = self.target_critic1(next_states, next_actions)
                next_q2 = self.target_critic2(next_states, next_actions)
                next_q = torch.minimum(next_q1, next_q2) - alpha * next_log_prob

                target_q = rewards + self.gamma * (1.0 - terminated) * next_q

            predicted_q1 = self.critic1(states, actions)
            predicted_q2 = self.critic2(states, actions)

            critic1_loss = F.mse_loss(predicted_q1, target_q)
            critic2_loss = F.mse_loss(predicted_q2, target_q)

            if not torch.isfinite(critic1_loss).item() or not torch.isfinite(
                critic2_loss
            ).item():
                raise ValueError("SAC produced a non-finite critic loss.")

            self.critic1_optimizer.zero_grad(set_to_none=True)
            self.critic2_optimizer.zero_grad(set_to_none=True)
            self.actor_optimizer.zero_grad(set_to_none=True)

            critic1_loss.backward()
            critic2_loss.backward()

            critic_gradient_norms = []

            for critic, optimizer in (
                (self.critic1, self.critic1_optimizer),
                (self.critic2, self.critic2_optimizer),
            ):
                gradients = [
                    parameter.grad
                    for parameter in critic.parameters()
                    if parameter.grad is not None
                ]

                if not gradients:
                    raise RuntimeError("SAC critic produced no gradients.")

                if not all(
                    torch.isfinite(gradient).all().item()
                    for gradient in gradients
                ):
                    raise ValueError("SAC critic produced non-finite gradients.")

                if self.gradient_clip is not None:
                    norm = nn.utils.clip_grad_norm_(
                        critic.parameters(),
                        self.gradient_clip,
                    )
                else:
                    norm = torch.sqrt(
                        sum(gradient.square().sum() for gradient in gradients)
                    )

                if not torch.isfinite(norm).item():
                    raise ValueError("SAC critic gradient norm is non-finite.")

                optimizer.step()
                critic_gradient_norms.append(norm.detach())

            # Freeze critic weights but retain gradients through sampled actions.
            critic_parameters = tuple(self.critic1.parameters()) + tuple(
                self.critic2.parameters()
            )
            critic_gradient_states = [
                parameter.requires_grad for parameter in critic_parameters
            ]

            for parameter in critic_parameters:
                parameter.requires_grad_(False)

            try:
                sampled_actions, log_prob = self.actor.sample(states)
                assert log_prob is not None

                actor_q1 = self.critic1(states, sampled_actions)
                actor_q2 = self.critic2(states, sampled_actions)
                actor_q = torch.minimum(actor_q1, actor_q2)

                actor_loss = (alpha * log_prob - actor_q).mean()

                if not torch.isfinite(actor_loss).item():
                    raise ValueError("SAC produced a non-finite actor loss.")

                actor_loss.backward()
            finally:
                for parameter, requires_grad in zip(
                    critic_parameters,
                    critic_gradient_states,
                ):
                    parameter.requires_grad_(requires_grad)

            actor_gradients = [
                parameter.grad
                for parameter in self.actor.parameters()
                if parameter.grad is not None
            ]

            if not actor_gradients:
                raise RuntimeError("SAC actor produced no gradients.")

            if not all(
                torch.isfinite(gradient).all().item()
                for gradient in actor_gradients
            ):
                raise ValueError("SAC actor produced non-finite gradients.")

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
                raise ValueError("SAC actor gradient norm is non-finite.")

            self.actor_optimizer.step()

            alpha_loss_value = 0.0

            if self.log_alpha is not None:
                assert self.alpha_optimizer is not None
                assert self.target_entropy is not None

                # Temperature optimization uses detached policy log probabilities.
                alpha_loss = -(
                    self.log_alpha
                    * (log_prob.detach() + float(self.target_entropy))
                ).mean()

                if not torch.isfinite(alpha_loss).item():
                    raise ValueError("SAC produced a non-finite alpha loss.")

                self.alpha_optimizer.zero_grad(set_to_none=True)
                alpha_loss.backward()

                if self.log_alpha.grad is None or not torch.isfinite(
                    self.log_alpha.grad
                ).all().item():
                    raise ValueError("SAC temperature gradient is invalid.")

                alpha_gradient_norm = self.log_alpha.grad.detach().abs()

                if self.gradient_clip is not None:
                    nn.utils.clip_grad_norm_(
                        [self.log_alpha],
                        self.gradient_clip,
                    )

                self.alpha_optimizer.step()
                alpha_loss_value = float(alpha_loss.detach().item())

            for optimizer in (
                self.actor_optimizer,
                self.critic1_optimizer,
                self.critic2_optimizer,
            ):
                for state in optimizer.state.values():
                    for value in state.values():
                        if torch.is_tensor(value) and not torch.isfinite(
                            value
                        ).all().item():
                            raise ValueError(
                                "SAC optimizer produced non-finite state."
                            )

            if self.alpha_optimizer is not None:
                for state in self.alpha_optimizer.state.values():
                    for value in state.values():
                        if torch.is_tensor(value) and not torch.isfinite(
                            value
                        ).all().item():
                            raise ValueError(
                                "SAC temperature optimizer produced non-finite state."
                            )

            for network in networks:
                if not all(
                    torch.isfinite(parameter).all().item()
                    for parameter in network.parameters()
                ):
                    raise ValueError("SAC produced non-finite network parameters.")

            if self.log_alpha is not None and not torch.isfinite(
                self.log_alpha
            ).item():
                raise ValueError("SAC produced a non-finite log temperature.")

            self.soft_update_targets()
            self.update_count += 1

            metrics = {
                "actor_loss": float(actor_loss.detach().item()),
                "critic1_loss": float(critic1_loss.detach().item()),
                "critic2_loss": float(critic2_loss.detach().item()),
                "alpha_loss": alpha_loss_value,
                "alpha": self.alpha,
                "mean_q1": float(predicted_q1.detach().mean().item()),
                "mean_q2": float(predicted_q2.detach().mean().item()),
                "mean_target_q": float(target_q.mean().item()),
                "actor_gradient_norm": float(actor_gradient_norm.detach().item()),
                "critic1_gradient_norm": float(critic_gradient_norms[0].item()),
                "critic2_gradient_norm": float(critic_gradient_norms[1].item()),
                "transitions": float(batch_size),
                "updates": float(self.update_count),
            }

            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError("SAC produced non-finite metrics.")

            return metrics

        except Exception:
            for network, state in zip(networks, rollback_networks):
                network.load_state_dict(state)

            for optimizer, state in zip(optimizers, rollback_optimizers):
                optimizer.load_state_dict(state)

            if self.log_alpha is not None and rollback_log_alpha is not None:
                with torch.no_grad():
                    self.log_alpha.copy_(rollback_log_alpha)

            if (
                self.alpha_optimizer is not None
                and rollback_alpha_optimizer is not None
            ):
                self.alpha_optimizer.load_state_dict(rollback_alpha_optimizer)

            self.update_count = rollback_update_count

            for optimizer in (
                self.actor_optimizer,
                self.critic1_optimizer,
                self.critic2_optimizer,
            ):
                optimizer.zero_grad(set_to_none=True)

            if self.alpha_optimizer is not None:
                self.alpha_optimizer.zero_grad(set_to_none=True)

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
