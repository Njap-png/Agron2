from __future__ import annotations

from typing import Callable, Hashable, TypeVar

from .interfaces import TreeSearchProblem
from .minimax import MinimaxResult


State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action", bound=Hashable)
Player = TypeVar("Player", bound=Hashable)


def alpha_beta(
    problem: TreeSearchProblem[State, Action, Player],
    depth_limit: int | None = None,
    evaluation_function: Callable[[State, Player], int | float] | None = None,
) -> MinimaxResult[Action]:
    """Find the best action using Minimax with Alpha-Beta pruning.

    Alpha tracks the best value guaranteed to the maximizing player.
    Beta tracks the best value guaranteed to the minimizing player.

    Branches that cannot improve the current decision are pruned.

    Utilities and evaluation values are measured from the perspective
    of the player who moves at the root.

    Args:
        problem: Game-search problem definition.
        depth_limit: Optional maximum number of actions explored.
        evaluation_function: Required when depth_limit is provided.
            Evaluates nonterminal states from the root player's
            perspective.

    Returns:
        MinimaxResult containing the selected action and search metrics.
    """

    from math import isfinite

    if depth_limit is not None:
        if isinstance(depth_limit, bool) or not isinstance(depth_limit, int):
            raise TypeError("depth_limit must be an integer or None.")

        if depth_limit < 0:
            raise ValueError("depth_limit must be nonnegative.")

        if evaluation_function is None:
            raise ValueError(
                "evaluation_function is required when depth_limit is set."
            )

    if evaluation_function is not None and not callable(evaluation_function):
        raise TypeError("evaluation_function must be callable.")

    root_state = problem.initial_state
    root_player = problem.player_to_move(root_state)

    nodes_expanded = 0
    nodes_visited = 0
    deepest_level = 0

    def evaluate(state: State) -> float:
        if problem.is_terminal(state):
            return problem.utility(state, root_player)

        if evaluation_function is None:
            return problem.utility(state, root_player)

        value = evaluation_function(state, root_player)

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Evaluation values must be real numbers.")

        if not isfinite(value):
            raise ValueError("Evaluation values must be finite.")

        return float(value)

    def search(
        state: State,
        depth: int,
        alpha: float,
        beta: float,
    ) -> tuple[float, Action | None]:
        nonlocal nodes_expanded, nodes_visited, deepest_level

        nodes_visited += 1
        deepest_level = max(deepest_level, depth)

        if problem.is_terminal(state):
            return problem.utility(state, root_player), None

        if depth_limit is not None and depth >= depth_limit:
            return evaluate(state), None

        actions = problem.actions(state)
        nodes_expanded += 1

        maximizing = (
            len(problem.players) == 1
            or problem.player_to_move(state) == root_player
        )

        best_value = float("-inf") if maximizing else float("inf")
        best_action = None

        for action in actions:
            next_state = problem.apply_action(state, action)

            child_value, _ = search(
                next_state,
                depth + 1,
                alpha,
                beta,
            )

            if maximizing:
                if child_value > best_value:
                    best_value = child_value
                    best_action = action

                alpha = max(alpha, best_value)
            else:
                if child_value < best_value:
                    best_value = child_value
                    best_action = action

                beta = min(beta, best_value)

            if alpha >= beta:
                break

        return best_value, best_action

    if problem.is_terminal(root_state):
        return MinimaxResult(
            best_action=None,
            value=problem.utility(root_state, root_player),
            nodes_expanded=0,
            nodes_visited=1,
            depth_reached=0,
        )

    if depth_limit == 0:
        return MinimaxResult(
            best_action=None,
            value=evaluate(root_state),
            nodes_expanded=0,
            nodes_visited=1,
            depth_reached=0,
        )

    value, best_action = search(
        root_state,
        0,
        float("-inf"),
        float("inf"),
    )

    return MinimaxResult(
        best_action=best_action,
        value=value,
        nodes_expanded=nodes_expanded,
        nodes_visited=nodes_visited,
        depth_reached=deepest_level,
    )


__all__ = ["alpha_beta"]
