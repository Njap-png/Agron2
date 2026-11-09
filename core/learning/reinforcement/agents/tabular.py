"""Adapters for tabular reinforcement-learning algorithms."""

from typing import Any

from core.learning.reinforcement.agents.base import (
    ReinforcementAgentInterface,
)
from core.learning.reinforcement.q_learning import QLearning
from core.learning.reinforcement.sarsa import SARSA
from core.learning.reinforcement.transitions import Transition


class TabularAgent(ReinforcementAgentInterface):
    """Common environment adapter for Q-Learning and SARSA."""

    agent_name = "tabular"

    def __init__(
        self,
        algorithm: QLearning | SARSA,
        actions: list[Any] | tuple[Any, ...],
    ) -> None:
        if not isinstance(algorithm, (QLearning, SARSA)):
            raise TypeError(
                "algorithm must be a QLearning or SARSA instance."
            )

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

        self.algorithm = algorithm
        self.actions = tuple(actions)
        self._pending_transition: Transition | None = None
        self._pending_context: dict[str, Any] = {}

    @property
    def is_configured(self) -> bool:
        """Tabular algorithms require no neural-network configuration."""

        return True

    def select_action(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> Any:
        """Choose an available environment action."""

        return self.algorithm.choose_action(
            observation,
            self.actions,
            deterministic=deterministic,
        )

    def observe(
        self,
        transition: Transition,
        **context: Any,
    ) -> None:
        """Validate and stage one transition for learning."""

        if not isinstance(transition, Transition):
            raise TypeError("transition must be a Transition instance.")

        if self._pending_transition is not None:
            raise RuntimeError(
                "A transition is already pending. Call learn() first."
            )

        unknown_context = set(context) - {
            "next_actions",
            "next_action",
        }

        if unknown_context:
            raise TypeError(
                f"Unexpected context arguments: {sorted(unknown_context)}"
            )

        if transition.action not in self.actions:
            raise ValueError("Transition action is not available to this agent.")

        if isinstance(self.algorithm, QLearning):
            if "next_action" in context:
                raise TypeError(
                    "Q-Learning uses next_actions, not next_action."
                )

            if transition.terminated:
                next_actions = []
            else:
                if "next_actions" not in context:
                    raise ValueError(
                        "Q-Learning requires next_actions for "
                        "non-terminal transitions."
                    )

                next_actions = context["next_actions"]

                if not isinstance(next_actions, (list, tuple)):
                    raise TypeError("next_actions must be a list or tuple.")

                if not next_actions:
                    raise ValueError(
                        "next_actions cannot be empty for a non-terminal "
                        "transition."
                    )

                for next_action_candidate in next_actions:
                    try:
                        hash(next_action_candidate)
                    except TypeError as error:
                        raise TypeError(
                            "Every next action must be hashable."
                        ) from error

                if len(set(next_actions)) != len(next_actions):
                    raise ValueError("next_actions must contain unique actions.")

                if any(action not in self.actions for action in next_actions):
                    raise ValueError(
                        "Every next action must belong to the agent's "
                        "available actions."
                    )

            prepared_context = {"next_actions": next_actions}

        else:
            if "next_actions" in context:
                raise TypeError(
                    "SARSA uses next_action, not next_actions."
                )

            if transition.terminated:
                next_action = None
            else:
                if "next_action" not in context:
                    raise ValueError(
                        "SARSA requires next_action for "
                        "non-terminal transitions."
                    )

                next_action = context["next_action"]

                if next_action not in self.actions:
                    raise ValueError(
                        "next_action must belong to the agent's "
                        "available actions."
                    )

            prepared_context = {"next_action": next_action}

        self._pending_transition = transition
        self._pending_context = prepared_context

    def learn(self) -> dict[str, float] | None:
        """Apply the pending tabular update."""

        if self._pending_transition is None:
            return None

        transition = self._pending_transition
        context = self._pending_context

        if isinstance(self.algorithm, QLearning):
            new_value = self.algorithm.update(
                transition.state,
                transition.action,
                transition.reward,
                transition.next_state,
                context["next_actions"],
                terminated=transition.terminated,
            )
        else:
            new_value = self.algorithm.update(
                transition.state,
                transition.action,
                transition.reward,
                transition.next_state,
                context["next_action"],
                terminated=transition.terminated,
            )

        self._pending_transition = None
        self._pending_context = {}

        return {"q_value": float(new_value)}

    def reset(self) -> None:
        """Discard pending adapter state without changing learned values."""

        self._pending_transition = None
        self._pending_context = {}

    def end_episode(self) -> float:
        """Decay the algorithm's exploration rate at episode completion."""

        if self._pending_transition is not None:
            raise RuntimeError(
                "Cannot end an episode while a transition is pending."
            )

        return self.algorithm.decay_epsilon()
