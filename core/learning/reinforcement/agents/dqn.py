"""Adapter for the Deep Q-Network reinforcement-learning algorithm."""

from numbers import Integral
from typing import Any

from core.learning.reinforcement.agents.base import (
    ReinforcementAgentInterface,
)
from core.learning.reinforcement.dqn import DQN
from core.learning.reinforcement.transitions import Transition


class DQNAgent(ReinforcementAgentInterface):
    """Adapt a discrete-action DQN to the shared agent interface."""

    agent_name = "dqn"

    def __init__(
        self,
        algorithm: DQN,
        actions: list[Any] | tuple[Any, ...],
    ) -> None:
        if not isinstance(algorithm, DQN):
            raise TypeError("algorithm must be a DQN instance.")

        if not isinstance(actions, (list, tuple)):
            raise TypeError("actions must be a list or tuple.")

        if not actions:
            raise ValueError("At least one action must be provided.")

        for action in actions:
            try:
                hash(action)
            except TypeError as error:
                raise TypeError("All actions must be hashable.") from error

        if len(set(actions)) != len(actions):
            raise ValueError("Actions must be unique.")

        if algorithm.is_configured and algorithm.action_dim != len(actions):
            raise ValueError(
                "The number of actions must match the configured DQN "
                "action dimension."
            )

        self.algorithm = algorithm
        self.actions = tuple(actions)
        self._action_to_index = {
            action: index for index, action in enumerate(self.actions)
        }

    @property
    def is_configured(self) -> bool:
        """Return whether the underlying DQN is configured."""

        return self.algorithm.is_configured

    def configure(self, observation_dim: int) -> None:
        """Configure DQN using the observation and action dimensions."""

        if isinstance(observation_dim, bool) or not isinstance(
            observation_dim, Integral
        ):
            raise TypeError("observation_dim must be a positive integer.")

        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")

        if self.algorithm.is_configured:
            raise RuntimeError("DQN is already configured.")

        self.algorithm.configure(
            observation_dim=int(observation_dim),
            action_dim=len(self.actions),
        )

    def select_action(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> Any:
        """Select an environment action through epsilon-greedy DQN."""

        action_index = self.algorithm.choose_action(
            observation,
            deterministic=deterministic,
        )

        if (
            isinstance(action_index, bool)
            or not isinstance(action_index, Integral)
            or not 0 <= action_index < len(self.actions)
        ):
            raise RuntimeError(
                "DQN returned an action index outside the configured range."
            )

        return self.actions[int(action_index)]

    def observe(
        self,
        transition: Transition,
        **context: Any,
    ) -> None:
        """Map and store one environment transition in replay memory."""

        if not isinstance(transition, Transition):
            raise TypeError("transition must be a Transition instance.")

        if context:
            raise TypeError(
                f"DQNAgent does not accept context arguments: "
                f"{sorted(context)}"
            )

        try:
            action_index = self._action_to_index[transition.action]
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Transition action is not available to this agent."
            ) from error

        self.algorithm.remember(
            state=transition.state,
            action=action_index,
            reward=transition.reward,
            next_state=transition.next_state,
            terminated=transition.terminated,
            truncated=transition.truncated,
        )

    def learn(self) -> dict[str, float] | None:
        """Perform one available DQN training update."""

        return self.algorithm.train_step()

    def reset(self) -> None:
        """Keep replay memory and learned parameters across episodes."""

    def end_episode(self) -> float:
        """Decay DQN exploration after an episode."""

        return self.algorithm.decay_epsilon()
