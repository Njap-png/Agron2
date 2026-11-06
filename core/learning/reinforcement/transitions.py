"""Experience transition structures for reinforcement learning."""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any


@dataclass(frozen=True, slots=True)
class Transition:
    """
    An immutable record of one environment interaction.

    terminated indicates a genuine terminal state.
    truncated indicates an episode stopped for an external limit.
    """

    state: Any
    action: Any
    reward: float
    next_state: Any
    terminated: bool
    truncated: bool

    def __post_init__(self) -> None:
        if isinstance(self.reward, bool) or not isinstance(self.reward, Real):
            raise TypeError("reward must be a real number, not a boolean.")

        if not math.isfinite(float(self.reward)):
            raise ValueError("reward must be finite.")

        if not isinstance(self.terminated, bool):
            raise TypeError("terminated must be a boolean.")

        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a boolean.")
