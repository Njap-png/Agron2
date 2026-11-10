from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, isinf
from typing import Callable, Generic, Hashable, Iterable, TypeVar


State = TypeVar("State", bound=Hashable)


def _validate_state(state: State) -> None:
    """Ensure that a search state can be used in sets and dictionaries."""

    try:
        hash(state)
    except TypeError as exc:
        raise TypeError("Search states must be hashable.") from exc


def _validate_cost(cost: int | float) -> float:
    """Validate and normalize a transition cost."""

    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        raise TypeError("Transition costs must be real numbers.")

    if not isfinite(cost) or cost < 0:
        raise ValueError(
            "Transition costs must be finite and non-negative."
        )

    return float(cost)


@dataclass(frozen=True)
class SearchProblem(Generic[State]):
    """Defines a state-space search problem."""

    initial_state: State
    goal_test: Callable[[State], bool]
    successor_function: Callable[
        [State], Iterable[tuple[State, float]]
    ]

    def __post_init__(self) -> None:
        _validate_state(self.initial_state)

        if not callable(self.goal_test):
            raise TypeError("goal_test must be callable.")

        if not callable(self.successor_function):
            raise TypeError("successor_function must be callable.")

    def is_goal(self, state: State) -> bool:
        """Check whether a state satisfies the goal condition."""

        _validate_state(state)
        result = self.goal_test(state)

        if not isinstance(result, bool):
            raise TypeError("goal_test must return a boolean.")

        return result

    def successors(self, state: State) -> list[tuple[State, float]]:
        """Return validated successor states and transition costs."""

        _validate_state(state)
        raw_successors = self.successor_function(state)

        try:
            iterator = iter(raw_successors)
        except TypeError as exc:
            raise TypeError(
                "successor_function must return an iterable."
            ) from exc

        validated = []

        for item in iterator:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    "Each successor must be a (state, cost) pair."
                )

            next_state, cost = item
            _validate_state(next_state)
            validated.append((next_state, _validate_cost(cost)))

        return validated


@dataclass(frozen=True)
class SearchResult(Generic[State]):
    """Standard result returned by a search algorithm."""

    found: bool
    path: tuple[State, ...] | None
    cost: float
    expanded_nodes: int
    generated_nodes: int
    algorithm: str

    def __post_init__(self) -> None:
        if not isinstance(self.found, bool):
            raise TypeError("found must be a boolean.")

        if (
            isinstance(self.cost, bool)
            or not isinstance(self.cost, (int, float))
        ):
            raise TypeError("Search result cost must be a real number.")

        if self.found:
            if not isinstance(self.path, tuple) or not self.path:
                raise ValueError(
                    "A successful result must contain a non-empty path."
                )

            for state in self.path:
                _validate_state(state)

            if not isfinite(self.cost) or self.cost < 0:
                raise ValueError(
                    "Successful path cost must be finite and non-negative."
                )
        else:
            if self.path is not None:
                raise ValueError(
                    "An unsuccessful result must have path=None."
                )

            if not isinf(self.cost) or self.cost < 0:
                raise ValueError(
                    "An unsuccessful result must have cost=math.inf."
                )

        for name, value in (
            ("expanded_nodes", self.expanded_nodes),
            ("generated_nodes", self.generated_nodes),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            raise ValueError("algorithm must be a non-empty string.")
