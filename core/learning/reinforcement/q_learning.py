"""Tabular Q-Learning algorithm."""

import math
import random
from numbers import Real
from typing import Any, Iterable


from core.interfaces import BaseLearningAlgorithmInterface


class QLearning(BaseLearningAlgorithmInterface):
    """
    Tabular Q-Learning with epsilon-greedy exploration.

    Q-values are stored as state-action pairs. States and actions
    must be hashable so they can be used as dictionary keys.
    """

    learning_algorithm_name = "q_learning"

    def __init__(
        self,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float | None = None,
        seed: int | None = None,
    ):
        self._validate_probability("learning_rate", learning_rate)
        self._validate_probability("discount_factor", discount_factor)
        self._validate_probability("epsilon", epsilon)
        self._validate_probability("epsilon_decay", epsilon_decay)

        if min_epsilon is None:
            min_epsilon = min(0.01, float(epsilon))
        else:
            self._validate_probability("min_epsilon", min_epsilon)

        if min_epsilon > epsilon:
            raise ValueError("min_epsilon cannot exceed epsilon.")

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an integer or None.")

        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)

        self._q_table: dict[tuple[Any, Any], float] = {}
        self._random = random.Random(seed)

    @staticmethod
    def _validate_probability(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")

        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    @staticmethod
    def _validate_hashable(value: Any, name: str) -> None:
        try:
            hash(value)
        except TypeError as error:
            raise TypeError(f"{name} must be hashable.") from error

    def get_q_value(self, state: Any, action: Any) -> float:
        """Return a state-action value, defaulting to zero."""

        self._validate_hashable(state, "state")
        self._validate_hashable(action, "action")

        return self._q_table.get((state, action), 0.0)

    def update(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any,
        next_actions: Iterable[Any],
        terminated: bool = False,
    ) -> float:
        """Update a Q-value using the Bellman optimality equation."""

        self._validate_hashable(state, "state")
        self._validate_hashable(action, "action")
        self._validate_hashable(next_state, "next_state")

        if isinstance(reward, bool) or not isinstance(reward, Real):
            raise TypeError("reward must be a real number.")

        if not math.isfinite(float(reward)):
            raise ValueError("reward must be finite.")

        if not isinstance(terminated, bool):
            raise TypeError("terminated must be a boolean.")

        actions = list(next_actions)

        for next_action in actions:
            self._validate_hashable(next_action, "next_action")

        if terminated:
            future_value = 0.0
        else:
            if not actions:
                raise ValueError(
                    "A non-terminal state must provide available next actions."
                )

            future_value = max(
                self.get_q_value(next_state, next_action)
                for next_action in actions
            )

        old_value = self.get_q_value(state, action)

        target = float(reward) + self.discount_factor * future_value

        new_value = old_value + self.learning_rate * (target - old_value)

        if not math.isfinite(new_value):
            raise ValueError("Q-value update produced a non-finite value.")

        self._q_table[(state, action)] = new_value

        return new_value

    def choose_action(
        self,
        state: Any,
        actions: Iterable[Any],
        deterministic: bool = False,
    ) -> Any:
        """Choose an action using epsilon-greedy or greedy selection."""

        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a boolean.")

        self._validate_hashable(state, "state")

        available_actions = list(actions)

        if not available_actions:
            raise ValueError("At least one action must be available.")

        for action in available_actions:
            self._validate_hashable(action, "action")

        if len(set(available_actions)) != len(available_actions):
            raise ValueError("Available actions must be unique.")

        if not deterministic and self._random.random() < self.epsilon:
            return self._random.choice(available_actions)

        values = [
            self.get_q_value(state, action)
            for action in available_actions
        ]

        best_value = max(values)

        best_actions = [
            action
            for action, value in zip(available_actions, values)
            if value == best_value
        ]

        if deterministic:
            return best_actions[0]

        return self._random.choice(best_actions)

    def decay_epsilon(self) -> float:
        """Reduce exploration while respecting the minimum epsilon."""

        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay,
        )

        return self.epsilon

    @property
    def q_table(self) -> dict[tuple[Any, Any], float]:
        """Return a copy of the learned Q-table."""

        return self._q_table.copy()
