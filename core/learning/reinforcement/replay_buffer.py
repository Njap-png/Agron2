"""Experience replay storage for reinforcement learning."""

import random
from collections import deque
from numbers import Integral

from core.learning.reinforcement.transitions import Transition


class ExperienceReplayBuffer:
    """
    Fixed-capacity experience replay buffer.

    Stores transitions and samples random batches without replacement.
    """

    def __init__(self, capacity: int, seed: int | None = None):
        if isinstance(capacity, bool) or not isinstance(capacity, Integral):
            raise TypeError("capacity must be a positive integer.")

        if capacity <= 0:
            raise ValueError("capacity must be greater than zero.")

        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise TypeError("seed must be an integer or None.")

        self.capacity = int(capacity)
        self._buffer: deque[Transition] = deque(maxlen=self.capacity)
        self._random = random.Random(seed)

    def add(self, transition: Transition) -> None:
        """Add an experience, discarding the oldest if capacity is reached."""

        if not isinstance(transition, Transition):
            raise TypeError("transition must be a Transition instance.")

        self._buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        """Sample distinct experiences uniformly at random."""

        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral):
            raise TypeError("batch_size must be a positive integer.")

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if self.is_empty:
            raise ValueError("Cannot sample from an empty replay buffer.")

        if batch_size > len(self):
            raise ValueError(
                "batch_size cannot exceed the number of stored transitions."
            )

        return self._random.sample(list(self._buffer), int(batch_size))

    def clear(self) -> None:
        """Remove all stored experiences."""

        self._buffer.clear()

    @property
    def is_empty(self) -> bool:
        """Return whether the buffer contains no experiences."""

        return len(self._buffer) == 0

    def __len__(self) -> int:
        return len(self._buffer)
