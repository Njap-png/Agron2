"""Deep Q-Network reinforcement learning algorithm."""

import math
import random
from numbers import Integral, Real
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.interfaces import BaseLearningAlgorithmInterface
from core.learning.reinforcement.dqn_network import DQNNetwork
from core.learning.reinforcement.replay_buffer import ExperienceReplayBuffer
from core.learning.reinforcement.prioritized_replay_buffer import (
    PrioritizedExperienceReplayBuffer,
)
from core.learning.reinforcement.transitions import Transition


class DQN(BaseLearningAlgorithmInterface):
    """
    Deep Q-Network with experience replay and a target network.

    Supports discrete actions and fixed-size vector observations.
    """

    learning_algorithm_name = "dqn"

    def __init__(
        self,
        observation_dim: int | None = None,
        action_dim: int | None = None,
        learning_rate: float = 1e-3,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float | None = None,
        replay_capacity: int = 10000,
        batch_size: int = 64,
        target_update_interval: int = 100,
        double_dqn: bool = False,
        dueling: bool = False,
        prioritized_replay: bool = False,
        priority_alpha: float = 0.6,
        priority_beta: float = 0.4,
        priority_epsilon: float = 1e-6,
        hidden_dims: tuple[int, ...] = (128, 128),
        gradient_clip: float | None = 10.0,
        seed: int | None = None,
    ) -> None:
        self._validate_positive_real("learning_rate", learning_rate)
        self._validate_probability("discount_factor", discount_factor)
        self._validate_probability("epsilon", epsilon)
        self._validate_probability("epsilon_decay", epsilon_decay)
        if min_epsilon is None:
            min_epsilon = min(0.01, float(epsilon))
        else:
            self._validate_probability("min_epsilon", min_epsilon)

        if min_epsilon > epsilon:
            raise ValueError("min_epsilon cannot exceed epsilon.")

        self._validate_positive_integer("replay_capacity", replay_capacity)
        self._validate_positive_integer("batch_size", batch_size)
        self._validate_positive_integer(
            "target_update_interval", target_update_interval
        )

        if not isinstance(double_dqn, bool):
            raise TypeError("double_dqn must be a boolean.")

        if not isinstance(dueling, bool):
            raise TypeError("dueling must be a boolean.")

        if not isinstance(prioritized_replay, bool):
            raise TypeError("prioritized_replay must be a boolean.")

        self._validate_probability("priority_alpha", priority_alpha)
        self._validate_probability("priority_beta", priority_beta)
        self._validate_positive_real("priority_epsilon", priority_epsilon)

        if gradient_clip is not None:
            self._validate_positive_real("gradient_clip", gradient_clip)

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise TypeError("seed must be an integer or None.")

        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.batch_size = int(batch_size)
        self.target_update_interval = int(target_update_interval)
        self.double_dqn = double_dqn
        self.dueling = dueling
        self.prioritized_replay = prioritized_replay
        self.priority_alpha = float(priority_alpha)
        self.priority_beta = float(priority_beta)
        self.priority_epsilon = float(priority_epsilon)
        self.hidden_dims = hidden_dims
        self.gradient_clip = (
            None if gradient_clip is None else float(gradient_clip)
        )

        if self.prioritized_replay:
            self.replay_buffer = PrioritizedExperienceReplayBuffer(
                capacity=int(replay_capacity),
                alpha=self.priority_alpha,
                beta=self.priority_beta,
                priority_epsilon=self.priority_epsilon,
                seed=None if seed is None else int(seed),
            )
        else:
            self.replay_buffer = ExperienceReplayBuffer(
                capacity=int(replay_capacity),
                seed=None if seed is None else int(seed),
            )

        self._random = random.Random(seed)
        self.online_network: DQNNetwork | None = None
        self.target_network: DQNNetwork | None = None
        self.optimizer: torch.optim.Optimizer | None = None

        self.observation_dim: int | None = None
        self.action_dim: int | None = None
        self.update_count = 0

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
    def _validate_positive_integer(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @property
    def is_configured(self) -> bool:
        """Return whether the observation and action dimensions are set."""

        return self.online_network is not None

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise RuntimeError(
                "DQN is not configured. Call configure() first."
            )

    def configure(
        self,
        observation_dim: int,
        action_dim: int,
    ) -> None:
        """Build the online network, target network, and optimizer."""

        if self.is_configured:
            raise RuntimeError("DQN is already configured.")

        self._validate_positive_integer("observation_dim", observation_dim)
        self._validate_positive_integer("action_dim", action_dim)

        online = DQNNetwork(
            observation_dim=int(observation_dim),
            action_dim=int(action_dim),
            hidden_dims=self.hidden_dims,
            dueling=self.dueling,
        )

        target = DQNNetwork(
            observation_dim=int(observation_dim),
            action_dim=int(action_dim),
            hidden_dims=self.hidden_dims,
            dueling=self.dueling,
        )

        target.load_state_dict(online.state_dict())
        target.eval()

        for parameter in target.parameters():
            parameter.requires_grad_(False)

        self.online_network = online
        self.target_network = target
        self.optimizer = torch.optim.AdamW(
            online.parameters(),
            lr=self.learning_rate,
        )

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)

    def _prepare_observation(self, observation: Any) -> torch.Tensor:
        """Convert an observation into a validated CPU float tensor."""

        self._require_configured()

        try:
            tensor = torch.as_tensor(observation, dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                "Observation must be convertible to a numerical tensor."
            ) from error

        if tensor.ndim != 1:
            raise ValueError("Each observation must be one-dimensional.")

        if tensor.shape[0] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"received {tensor.shape[0]}."
            )

        if not torch.isfinite(tensor).all().item():
            raise ValueError("Observation values must be finite.")

        return tensor.detach().to(device="cpu", dtype=torch.float32).clone()

    def choose_action(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> int:
        """Choose an action using epsilon-greedy or greedy selection."""

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        self._require_configured()
        state = self._prepare_observation(observation)

        if not deterministic and self._random.random() < self.epsilon:
            return self._random.randrange(self.action_dim)

        assert self.online_network is not None

        was_training = self.online_network.training
        self.online_network.eval()

        try:
            with torch.no_grad():
                q_values = self.online_network(state)
                action = int(q_values.argmax(dim=1).item())
        finally:
            self.online_network.train(was_training)

        return action

    def remember(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Store one validated environment transition."""

        self._require_configured()

        if isinstance(action, bool) or not isinstance(action, Integral):
            raise TypeError("action must be an integer.")

        if not 0 <= action < self.action_dim:
            raise ValueError("action is outside the configured action range.")

        transition = Transition(
            state=self._prepare_observation(state),
            action=int(action),
            reward=reward,
            next_state=self._prepare_observation(next_state),
            terminated=terminated,
            truncated=truncated,
        )

        self.replay_buffer.add(transition)

    def decay_epsilon(self) -> float:
        """Reduce exploration while respecting the minimum epsilon."""

        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )

        return self.epsilon

    def sync_target_network(self) -> None:
        """Copy the online network parameters into the target network."""

        self._require_configured()

        assert self.online_network is not None
        assert self.target_network is not None

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )
        self.target_network.eval()

    def train_step(
        self,
        batch_size: int | None = None,
    ) -> dict[str, float] | None:
        """
        Perform one DQN update using uniform or prioritized replay.

        Returns None when the replay buffer does not contain enough
        transitions to form a complete batch.
        """

        self._require_configured()

        if batch_size is None:
            batch_size = self.batch_size
        else:
            self._validate_positive_integer("batch_size", batch_size)

        if len(self.replay_buffer) < batch_size:
            return None

        assert self.online_network is not None
        assert self.target_network is not None
        assert self.optimizer is not None

        if self.prioritized_replay:
            transitions, replay_indices, importance_weights = (
                self.replay_buffer.sample(int(batch_size))
            )
        else:
            transitions = self.replay_buffer.sample(int(batch_size))
            replay_indices = None
            importance_weights = None

        states = torch.stack([item.state for item in transitions])
        actions = torch.tensor(
            [item.action for item in transitions],
            dtype=torch.long,
        )
        rewards = torch.tensor(
            [item.reward for item in transitions],
            dtype=torch.float32,
        )
        next_states = torch.stack(
            [item.next_state for item in transitions]
        )
        terminated = torch.tensor(
            [item.terminated for item in transitions],
            dtype=torch.float32,
        )

        self.online_network.train()

        predicted_q_values = self.online_network(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                # Online network selects the best next action.
                next_actions = self.online_network(next_states).argmax(
                    dim=1,
                    keepdim=True,
                )

                # Target network evaluates the selected actions.
                next_q_values = self.target_network(next_states).gather(
                    1,
                    next_actions,
                ).squeeze(1)
            else:
                # Standard DQN selects and evaluates using the target network.
                next_q_values = self.target_network(next_states).max(
                    dim=1
                ).values

            targets = (
                rewards
                + self.discount_factor
                * (1.0 - terminated)
                * next_q_values
            )

        td_errors = targets - predicted_q_values
        individual_losses = F.smooth_l1_loss(
            predicted_q_values,
            targets,
            reduction="none",
        )

        if self.prioritized_replay:
            weights = torch.as_tensor(
                importance_weights,
                dtype=individual_losses.dtype,
            )
            loss = (individual_losses * weights).mean()
        else:
            loss = individual_losses.mean()

        if not torch.isfinite(loss).item():
            raise ValueError("DQN produced a non-finite loss.")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        gradients = [
            parameter.grad
            for parameter in self.online_network.parameters()
            if parameter.grad is not None
        ]

        if not gradients:
            self.optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("DQN produced no gradients.")

        if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
            self.optimizer.zero_grad(set_to_none=True)
            raise ValueError("DQN produced non-finite gradients.")

        if self.gradient_clip is not None:
            gradient_norm = nn.utils.clip_grad_norm_(
                self.online_network.parameters(),
                self.gradient_clip,
            )
        else:
            gradient_norm = torch.sqrt(
                sum(gradient.square().sum() for gradient in gradients)
            )

        self.optimizer.step()

        if self.prioritized_replay:
            self.replay_buffer.update_priorities(
                replay_indices,
                td_errors.detach().abs().cpu().tolist(),
            )

        self.update_count += 1

        if self.update_count % self.target_update_interval == 0:
            self.sync_target_network()

        return {
            "loss": float(loss.detach().item()),
            "mean_q": float(predicted_q_values.detach().mean().item()),
            "mean_target": float(targets.mean().item()),
            "epsilon": float(self.epsilon),
            "gradient_norm": float(gradient_norm.detach().item()),
            "updates": float(self.update_count),
        }
