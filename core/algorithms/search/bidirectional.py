from __future__ import annotations

import heapq
from itertools import count
from math import inf
from typing import Callable, Hashable, TypeVar

from .interfaces import SearchProblem, SearchResult


State = TypeVar("State", bound=Hashable)


def bidirectional_search(
    problem: SearchProblem[State],
    goal_state: State,
    reverse_successor_function: Callable[
        [State], list[tuple[State, float]]
    ],
) -> SearchResult[State]:
    """Find a minimum-cost path using bidirectional Dijkstra search.

    The reverse successor function must return incoming neighbours
    and the costs of their corresponding forward edges.

    All transition costs must be non-negative.
    """

    if not problem.is_goal(goal_state):
        raise ValueError("goal_state must satisfy the problem's goal_test.")

    if not callable(reverse_successor_function):
        raise TypeError("reverse_successor_function must be callable.")

    initial = problem.initial_state

    if initial == goal_state:
        return SearchResult(
            True,
            (initial,),
            0.0,
            0,
            1,
            "bidirectional_search",
        )

    reverse_problem = SearchProblem(
        initial_state=goal_state,
        goal_test=lambda state: False,
        successor_function=reverse_successor_function,
    )

    sequence = count()

    forward_frontier = [(0.0, next(sequence), initial)]
    backward_frontier = [(0.0, next(sequence), goal_state)]

    forward_distances = {initial: 0.0}
    backward_distances = {goal_state: 0.0}

    forward_parents: dict[State, State | None] = {
        initial: None
    }

    backward_next: dict[State, State | None] = {
        goal_state: None
    }

    best_cost = inf
    meeting_state: State | None = None

    expanded = 0
    generated = 2

    def clean_frontier(
        frontier: list[tuple[float, int, State]],
        distances: dict[State, float],
    ) -> None:
        while frontier:
            distance, _, state = frontier[0]

            if distance == distances.get(state, inf):
                break

            heapq.heappop(frontier)

    while forward_frontier and backward_frontier:
        clean_frontier(forward_frontier, forward_distances)
        clean_frontier(backward_frontier, backward_distances)

        if not forward_frontier or not backward_frontier:
            break

        forward_min = forward_frontier[0][0]
        backward_min = backward_frontier[0][0]

        if forward_min + backward_min >= best_cost:
            break

        if forward_min <= backward_min:
            distance, _, state = heapq.heappop(forward_frontier)

            if state in backward_distances:
                candidate = distance + backward_distances[state]

                if candidate < best_cost:
                    best_cost = candidate
                    meeting_state = state

            expanded += 1

            for next_state, step_cost in problem.successors(state):
                new_distance = distance + step_cost

                if new_distance >= forward_distances.get(
                    next_state, inf
                ):
                    continue

                forward_distances[next_state] = new_distance
                forward_parents[next_state] = state
                generated += 1

                heapq.heappush(
                    forward_frontier,
                    (
                        new_distance,
                        next(sequence),
                        next_state,
                    ),
                )

                if next_state in backward_distances:
                    candidate = (
                        new_distance + backward_distances[next_state]
                    )

                    if candidate < best_cost:
                        best_cost = candidate
                        meeting_state = next_state

        else:
            distance, _, state = heapq.heappop(backward_frontier)

            if state in forward_distances:
                candidate = distance + forward_distances[state]

                if candidate < best_cost:
                    best_cost = candidate
                    meeting_state = state

            expanded += 1

            for previous_state, step_cost in reverse_problem.successors(
                state
            ):
                new_distance = distance + step_cost

                if new_distance >= backward_distances.get(
                    previous_state, inf
                ):
                    continue

                backward_distances[previous_state] = new_distance
                backward_next[previous_state] = state
                generated += 1

                heapq.heappush(
                    backward_frontier,
                    (
                        new_distance,
                        next(sequence),
                        previous_state,
                    ),
                )

                if previous_state in forward_distances:
                    candidate = (
                        new_distance + forward_distances[previous_state]
                    )

                    if candidate < best_cost:
                        best_cost = candidate
                        meeting_state = previous_state

    if meeting_state is None:
        return SearchResult(
            False,
            None,
            inf,
            expanded,
            generated,
            "bidirectional_search",
        )

    forward_path = []
    current = meeting_state

    while current is not None:
        forward_path.append(current)
        current = forward_parents[current]

    forward_path.reverse()

    backward_path = []
    current = backward_next[meeting_state]

    while current is not None:
        backward_path.append(current)
        current = backward_next[current]

    complete_path = tuple(forward_path + backward_path)

    return SearchResult(
        True,
        complete_path,
        best_cost,
        expanded,
        generated,
        "bidirectional_search",
    )


__all__ = ["bidirectional_search"]
