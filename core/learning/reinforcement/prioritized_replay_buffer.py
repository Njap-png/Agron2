"""Prioritized experience replay for reinforcement learning."""

import math
import random
from numbers import Integral, Real

import numpy as np

from core.learning.reinforcement.transitions import Transition


class PrioritizedExperienceReplayBuffer:
    """Fixed-capacity replay buffer using proportional prioritization."""

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        priority_epsilon: float = 1e-6,
        seed: int | None = None,
    ) -> None:
        self._validate_positive_integer("capacity", capacity)
        self._validate_probability("alpha", alpha)
        self._validate_probability("beta", beta)
        self._validate_positive_real("priority_epsilon", priority_epsilon)

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise TypeError("seed must be an integer or None.")

        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.priority_epsilon = float(priority_epsilon)

        self._tree_capacity = 1
        while self._tree_capacity < self.capacity:
            self._tree_capacity *= 2

        self._tree = np.zeros(2 * self._tree_capacity, dtype=np.float64)
        self._data: list[Transition | None] = [None] * self.capacity
        self._next_index = 0
        self._size = 0
        self._max_priority = 1.0
        self._random = random.Random(seed)

    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a positive integer.")
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @staticmethod
    def _validate_positive_real(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    @staticmethod
    def _validate_nonnegative_real(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")

    @staticmethod
    def _validate_probability(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    def _set_leaf_priority(self, index: int, priority: float) -> None:
        node = self._tree_capacity + index
        difference = priority - self._tree[node]

        while node >= 1:
            self._tree[node] += difference
            node //= 2

    def _find_prefix_sum_index(self, mass: float) -> int:
        total = self.total_priority

        if not 0.0 <= mass < total:
            raise ValueError("mass must be within the priority total.")

        node = 1

        while node < self._tree_capacity:
            left = 2 * node

            if mass < self._tree[left]:
                node = left
            else:
                mass -= self._tree[left]
                node = left + 1

        index = node - self._tree_capacity

        if index >= self._size:
            raise RuntimeError("Priority tree selected an empty slot.")

        return index

    def add(self, transition: Transition, priority: float | None = None) -> int:
        """Store a transition and return its replay-buffer index."""

        if not isinstance(transition, Transition):
            raise TypeError("transition must be a Transition instance.")

        if priority is None:
            priority = self._max_priority
        else:
            self._validate_nonnegative_real("priority", priority)

        raw_priority = float(priority) + self.priority_epsilon
        scaled_priority = raw_priority ** self.alpha

        index = self._next_index
        self._data[index] = transition
        self._set_leaf_priority(index, scaled_priority)

        self._max_priority = max(self._max_priority, float(priority))
        self._next_index = (self._next_index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

        return index

    def sample(
        self,
        batch_size: int,
    ) -> tuple[list[Transition], list[int], np.ndarray]:
        """Sample prioritized transitions and normalized importance weights."""

        self._validate_positive_integer("batch_size", batch_size)

        if self.is_empty:
            raise ValueError("Cannot sample from an empty replay buffer.")

        if batch_size > self._size:
            raise ValueError(
                "batch_size cannot exceed the number of stored transitions."
            )

        total = self.total_priority

        if not math.isfinite(total) or total <= 0.0:
            raise RuntimeError("Priority total must be finite and positive.")

        segment = total / batch_size
        indices: list[int] = []
        transitions: list[Transition] = []
        probabilities: list[float] = []

        for item in range(batch_size):
            lower = segment * item
            upper = segment * (item + 1)
            mass = self._random.uniform(lower, upper)

            if mass >= total:
                mass = math.nextafter(total, 0.0)

            index = self._find_prefix_sum_index(mass)
            transition = self._data[index]

            if transition is None:
                raise RuntimeError("Priority tree selected an empty transition.")

            leaf_priority = self._tree[self._tree_capacity + index]
            probability = leaf_priority / total

            indices.append(index)
            transitions.append(transition)
            probabilities.append(probability)

        weights = np.asarray(
            [(self._size * probability) ** (-self.beta)
             for probability in probabilities],
            dtype=np.float32,
        )
        weights /= weights.max()

        return transitions, indices, weights

    def update_priorities(
        self,
        indices: list[int],
        priorities: list[float],
    ) -> None:
        """Update sampled transition priorities using new TD errors."""

        if len(indices) != len(priorities):
            raise ValueError("indices and priorities must have equal lengths.")

        for index, priority in zip(indices, priorities):
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError("index must be a nonnegative integer.")

            if index < 0:
                raise ValueError("index must be nonnegative.")

            if index >= self._size:
                raise ValueError("index is outside the populated buffer.")

            self._validate_nonnegative_real("priority", priority)

            raw_priority = float(priority) + self.priority_epsilon
            scaled_priority = raw_priority ** self.alpha

            self._set_leaf_priority(int(index), scaled_priority)
            self._max_priority = max(self._max_priority, float(priority))

    def clear(self) -> None:
        """Remove all stored transitions and reset priorities."""

        self._tree.fill(0.0)
        self._data = [None] * self.capacity
        self._next_index = 0
        self._size = 0
        self._max_priority = 1.0

    @property
    def total_priority(self) -> float:
        """Return the sum of all active priorities."""

        return float(self._tree[1])

    @property
    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size
