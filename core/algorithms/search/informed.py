from __future__ import annotations

import heapq
from itertools import count
from math import inf, isfinite
from typing import Callable, Hashable, TypeVar

from .interfaces import SearchProblem, SearchResult


State = TypeVar("State", bound=Hashable)
Heuristic = Callable[[State], float]


def _estimate(heuristic: Heuristic[State], state: State) -> float:
    """Calculate and validate a heuristic estimate."""

    value = heuristic(state)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Heuristic estimates must be real numbers.")

    if not isfinite(value) or value < 0:
        raise ValueError(
            "Heuristic estimates must be finite and non-negative."
        )

    return float(value)


def greedy_best_first_search(
    problem: SearchProblem[State],
    heuristic: Heuristic[State],
) -> SearchResult[State]:
    """Find a goal using estimated distance alone.

    Greedy Best-First Search is not guaranteed to find a minimum-cost
    path, even when the heuristic is admissible.
    """

    if not callable(heuristic):
        raise TypeError("heuristic must be callable.")

    initial = problem.initial_state
    sequence = count()

    frontier = [
        (_estimate(heuristic, initial), next(sequence), initial, (initial,), 0.0)
    ]
    visited = {initial}

    expanded = 0
    generated = 1

    while frontier:
        _, _, state, path, path_cost = heapq.heappop(frontier)

        if problem.is_goal(state):
            return SearchResult(
                True,
                path,
                path_cost,
                expanded,
                generated,
                "greedy_best_first_search",
            )

        expanded += 1

        for next_state, step_cost in problem.successors(state):
            if next_state in visited:
                continue

            visited.add(next_state)
            generated += 1

            priority = _estimate(heuristic, next_state)

            heapq.heappush(
                frontier,
                (
                    priority,
                    next(sequence),
                    next_state,
                    path + (next_state,),
                    path_cost + step_cost,
                ),
            )

    return SearchResult(
        False,
        None,
        inf,
        expanded,
        generated,
        "greedy_best_first_search",
    )


def a_star_search(
    problem: SearchProblem[State],
    heuristic: Heuristic[State],
) -> SearchResult[State]:
    """Find a minimum-cost path using the A* search algorithm.

    Optimality is guaranteed when the heuristic is admissible.
    States are reopened when a cheaper path is discovered, supporting
    admissible but inconsistent heuristics.
    """

    if not callable(heuristic):
        raise TypeError("heuristic must be callable.")

    initial = problem.initial_state
    sequence = count()

    initial_estimate = _estimate(heuristic, initial)

    frontier = [
        (
            initial_estimate,
            next(sequence),
            0.0,
            initial,
            (initial,),
        )
    ]

    best_cost = {initial: 0.0}

    expanded = 0
    generated = 1

    while frontier:
        _, _, path_cost, state, path = heapq.heappop(frontier)

        if path_cost > best_cost.get(state, inf):
            continue

        if problem.is_goal(state):
            return SearchResult(
                True,
                path,
                path_cost,
                expanded,
                generated,
                "a_star_search",
            )

        expanded += 1

        for next_state, step_cost in problem.successors(state):
            new_cost = path_cost + step_cost

            if new_cost >= best_cost.get(next_state, inf):
                continue

            best_cost[next_state] = new_cost
            generated += 1

            estimate = _estimate(heuristic, next_state)

            heapq.heappush(
                frontier,
                (
                    new_cost + estimate,
                    next(sequence),
                    new_cost,
                    next_state,
                    path + (next_state,),
                ),
            )

    return SearchResult(
        False,
        None,
        inf,
        expanded,
        generated,
        "a_star_search",
    )


__all__ = [
    "greedy_best_first_search",
    "a_star_search",
]
