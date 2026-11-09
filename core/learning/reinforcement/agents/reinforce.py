"""Adapter for the episodic REINFORCE policy-gradient algorithm."""

from numbers import Integral
from typing import Any

from core.learning.reinforcement.agents.base import (
    ReinforcementAgentInterface,
)
from core.learning.reinforcement.reinforce import REINFORCE
from core.learning.reinforcement.transitions import Transition


class REINFORCEAgent(ReinforcementAgentInterface):
    """Adapt discrete-action REINFORCE to the shared agent interface."""

    agent_name = "reinforce"

    def __init__(
        self,
        algorithm: REINFORCE,
        actions: list[Any] | tuple[Any, ...],
    ) -> None:
        if not isinstance(algorithm, REINFORCE):
            raise TypeError("algorithm must be a REINFORCE instance.")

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
                "The number of actions must match the configured REINFORCE "
                "action dimension."
            )

        self.algorithm = algorithm
        self.actions = tuple(actions)
        self._action_to_index = {
            action: index for index, action in enumerate(self.actions)
        }
        self._episode_complete = False

    @property
    def is_configured(self) -> bool:
        """Return whether the underlying policy network is configured."""

        return self.algorithm.is_configured

    def configure(self, observation_dim: int) -> None:
        """Configure REINFORCE using the observation and action dimensions."""

        if isinstance(observation_dim, bool) or not isinstance(
            observation_dim, Integral
        ):
            raise TypeError("observation_dim must be a positive integer.")

        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")

        if self.algorithm.is_configured:
            raise RuntimeError("REINFORCE is already configured.")

        self.algorithm.configure(
            observation_dim=int(observation_dim),
            action_dim=len(self.actions),
        )

    def select_action(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> Any:
        """Select and return an environment action."""

        if self._episode_complete:
            raise RuntimeError(
                "The episode is complete. Call learn() or "
                "discard_episode() before selecting another action."
            )

        action_index, _ = self.algorithm.select_action(
            observation,
            deterministic=deterministic,
        )

        if (
            isinstance(action_index, bool)
            or not isinstance(action_index, Integral)
            or not 0 <= action_index < len(self.actions)
        ):
            raise RuntimeError(
                "REINFORCE returned an action index outside the configured "
                "range."
            )

        return self.actions[int(action_index)]

    def observe(
        self,
        transition: Transition,
        **context: Any,
    ) -> None:
        """Store one transition in the current REINFORCE episode."""

        if not isinstance(transition, Transition):
            raise TypeError("transition must be a Transition instance.")

        if context:
            raise TypeError(
                "REINFORCEAgent does not accept context arguments: "
                f"{sorted(context)}"
            )

        if self._episode_complete:
            raise RuntimeError(
                "The previous episode is complete. Call learn() or "
                "discard_episode() before observing another transition."
            )

        if transition.truncated and not transition.terminated:
            raise ValueError(
                "REINFORCE cannot learn from a truncated-only episode "
                "because it does not support return bootstrapping. "
                "Call discard_episode() to abandon the incomplete episode."
            )

        try:
            action_index = self._action_to_index[transition.action]
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Transition action is not available to this agent."
            ) from error

        self.algorithm.remember(
            observation=transition.state,
            action=action_index,
            reward=transition.reward,
        )

        if transition.terminated:
            self._episode_complete = True

    def learn(self) -> dict[str, float] | None:
        """Update the policy only after a complete episode."""

        if not self._episode_complete:
            return None

        metrics = self.algorithm.update()

        if metrics is not None:
            self._episode_complete = False

        return metrics

    def reset(self) -> None:
        """Preserve collected episode experience and learned parameters."""

    def discard_episode(self) -> None:
        """Explicitly discard the current episode without updating."""

        self.algorithm.reset_episode()
        self._episode_complete = False
