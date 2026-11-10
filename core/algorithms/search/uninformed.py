from __future__ import annotations

import heapq
from collections import deque
from itertools import count
from math import inf
from typing import Hashable, TypeVar

from .interfaces import SearchProblem, SearchResult


State = TypeVar("State", bound=Hashable)


def _validate_depth_limit(max_depth: int | None) -> None:
    if max_depth is not None:
        if isinstance(max_depth, bool) or not isinstance(max_depth, int):
            raise TypeError("max_depth must be an integer or None.")

        if max_depth < 0:
            raise ValueError("max_depth cannot be negative.")


def breadth_first_search(
    problem: SearchProblem[State],
) -> SearchResult[State]:
    """Find a path with the fewest edges using breadth-first search.

    Transition costs are accumulated for reporting, but BFS does not
    guarantee the least expensive path when edge costs differ.
    """

    initial = problem.initial_state
    frontier = deque([(initial, (initial,), 0.0)])
    visited = {initial}

    expanded = 0
    generated = 1

    while frontier:
        state, path, path_cost = frontier.popleft()

        if problem.is_goal(state):
            return SearchResult(
                True, path, path_cost, expanded, generated,
                "breadth_first_search",
            )

        expanded += 1

        for next_state, step_cost in problem.successors(state):
            if next_state in visited:
                continue

            visited.add(next_state)
            generated += 1

            frontier.append(
                (
                    next_state,
                    path + (next_state,),
                    path_cost + step_cost,
                )
            )

    return SearchResult(
        False, None, inf, expanded, generated,
        "breadth_first_search",
    )


def depth_first_search(
    problem: SearchProblem[State],
    max_depth: int | None = None,
) -> SearchResult[State]:
    """Find a path using depth-first search.

    When max_depth is supplied, paths deeper than that limit are
    not explored. Cycles within the current path are rejected.
    """

    _validate_depth_limit(max_depth)

    initial = problem.initial_state
    frontier = [(initial, (initial,), 0.0)]
    expanded = 0
    generated = 1

    while frontier:
        state, path, path_cost = frontier.pop()

        if problem.is_goal(state):
            return SearchResult(
                True, path, path_cost, expanded, generated,
                "depth_first_search",
            )

        depth = len(path) - 1

        if max_depth is not None and depth >= max_depth:
            continue

        expanded += 1
        path_states = set(path)

        successors = problem.successors(state)

        for next_state, step_cost in reversed(successors):
            if next_state in path_states:
                continue

            generated += 1

            frontier.append(
                (
                    next_state,
                    path + (next_state,),
                    path_cost + step_cost,
                )
            )

    return SearchResult(
        False, None, inf, expanded, generated,
        "depth_first_search",
    )


def uniform_cost_search(
    problem: SearchProblem[State],
) -> SearchResult[State]:
    """Find a minimum-cost path using uniform-cost search.

    Transition costs must be non-negative. A state can be revisited
    when a cheaper path to it is discovered.
    """

    initial = problem.initial_state
    sequence = count()

    frontier = [(0.0, next(sequence), initial, (initial,))]
    best_cost = {initial: 0.0}

    expanded = 0
    generated = 1

    while frontier:
        path_cost, _, state, path = heapq.heappop(frontier)

        if path_cost > best_cost.get(state, inf):
            continue

        if problem.is_goal(state):
            return SearchResult(
                True, path, path_cost, expanded, generated,
                "uniform_cost_search",
            )

        expanded += 1

        for next_state, step_cost in problem.successors(state):
            new_cost = path_cost + step_cost

            if new_cost >= best_cost.get(next_state, inf):
                continue

            best_cost[next_state] = new_cost
            generated += 1

            heapq.heappush(
                frontier,
                (
                    new_cost,
                    next(sequence),
                    next_state,
                    path + (next_state,),
                ),
            )

    return SearchResult(
        False, None, inf, expanded, generated,
        "uniform_cost_search",
    )


def iterative_deepening_search(
    problem: SearchProblem[State],
    max_depth: int | None = None,
) -> SearchResult[State]:
    """Find a shallow solution using increasing depth-limited searches.

    If max_depth is None, limits increase until a solution is found
    or the finite search space has been exhausted.
    """

    _validate_depth_limit(max_depth)

    total_expanded = 0
    total_generated = 0
    depth_limit = 0

    while True:
        initial = problem.initial_state
        frontier = [(initial, (initial,), 0.0)]
        expanded = 0
        generated = 1
        cutoff_reached = False

        while frontier:
            state, path, path_cost = frontier.pop()

            if problem.is_goal(state):
                return SearchResult(
                    True,
                    path,
                    path_cost,
                    total_expanded + expanded,
                    total_generated + generated,
                    "iterative_deepening_search",
                )

            depth = len(path) - 1

            if depth >= depth_limit:
                cutoff_reached = True
                continue

            expanded += 1
            path_states = set(path)

            successors = problem.successors(state)

            for next_state, step_cost in reversed(successors):
                if next_state in path_states:
                    continue

                generated += 1

                frontier.append(
                    (
                        next_state,
                        path + (next_state,),
                        path_cost + step_cost,
                    )
                )

        total_expanded += expanded
        total_generated += generated

        if not cutoff_reached:
            break

        if max_depth is not None and depth_limit >= max_depth:
            break

        depth_limit += 1

    return SearchResult(
        False,
        None,
        inf,
        total_expanded,
        total_generated,
        "iterative_deepening_search",
    )


__all__ = [
    "breadth_first_search",
    "depth_first_search",
    "uniform_cost_search",
    "iterative_deepening_search",
]
