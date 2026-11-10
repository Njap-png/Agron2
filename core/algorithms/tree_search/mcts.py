from __future__ import annotations

import random
from math import isfinite
from typing import Callable, Hashable, TypeVar

from .interfaces import TreeSearchProblem
from .minimax import MinimaxResult
from .node import TreeNode
from .uct import select_uct_child


State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action", bound=Hashable)
Player = TypeVar("Player", bound=Hashable)


RolloutPolicy = Callable[
    [State, tuple[Action, ...], random.Random],
    Action,
]


def monte_carlo_tree_search(
    problem: TreeSearchProblem[State, Action, Player],
    iterations: int = 1000,
    exploration_constant: float = 2 ** 0.5,
    max_rollout_depth: int = 100,
    rollout_policy: RolloutPolicy | None = None,
    seed: int | None = None,
) -> MinimaxResult[Action]:
    """Select an action using Monte Carlo Tree Search.

    MCTS uses four stages:
        1. Selection: follow UCT scores through the existing tree.
        2. Expansion: add one unexplored legal action.
        3. Simulation: play forward using a rollout policy.
        4. Backpropagation: update values along the selected path.

    All stored values are measured from the root player's perspective.
    At opponent nodes, UCT minimizes exploitation while preserving
    the exploration bonus.

    Args:
        problem: Game-search problem definition.
        iterations: Number of MCTS simulations.
        exploration_constant: UCT exploration strength.
        max_rollout_depth: Maximum actions in one simulation.
        rollout_policy: Optional function receiving state, legal actions,
            and the random generator. Defaults to uniform random choice.
        seed: Optional random seed for reproducibility.

    Returns:
        MinimaxResult containing the selected action and metrics.
    """

    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be an integer.")

    if iterations < 1:
        raise ValueError("iterations must be positive.")

    if isinstance(max_rollout_depth, bool) or not isinstance(
        max_rollout_depth, int
    ):
        raise TypeError("max_rollout_depth must be an integer.")

    if max_rollout_depth < 1:
        raise ValueError("max_rollout_depth must be positive.")

    if (
        isinstance(exploration_constant, bool)
        or not isinstance(exploration_constant, (int, float))
    ):
        raise TypeError("exploration_constant must be a real number.")

    if not isfinite(exploration_constant) or exploration_constant < 0:
        raise ValueError(
            "exploration_constant must be finite and nonnegative."
        )

    if rollout_policy is not None and not callable(rollout_policy):
        raise TypeError("rollout_policy must be callable.")

    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int)
    ):
        raise TypeError("seed must be an integer or None.")

    rng = random.Random(seed)

    root_state = problem.initial_state
    root_player = problem.player_to_move(root_state)

    if problem.is_terminal(root_state):
        return MinimaxResult(
            best_action=None,
            value=problem.utility(root_state, root_player),
            nodes_expanded=0,
            nodes_visited=1,
            depth_reached=0,
        )

    root = TreeNode(
        root_state,
        untried_actions=list(problem.actions(root_state)),
    )

    nodes_expanded = 0
    nodes_visited = 0
    deepest_level = 0

    def choose_action(state: State) -> Action:
        actions = problem.actions(state)

        if rollout_policy is None:
            return rng.choice(actions)

        action = rollout_policy(state, actions, rng)

        if action not in actions:
            raise ValueError(
                "rollout_policy returned an action that is not legal."
            )

        return action

    def simulate(state: State) -> float:
        current_state = state

        for _ in range(max_rollout_depth):
            if problem.is_terminal(current_state):
                return problem.utility(current_state, root_player)

            action = choose_action(current_state)
            current_state = problem.apply_action(current_state, action)

        # A nonterminal state at the rollout limit receives its
        # problem-defined utility estimate.
        return problem.utility(current_state, root_player)

    for _ in range(iterations):
        node = root
        state = root_state
        path = [root]
        depth = 0

        # 1. Selection.
        while (
            not problem.is_terminal(state)
            and node.is_fully_expanded
            and node.children
        ):
            maximizing = (
                len(problem.players) == 1
                or problem.player_to_move(state) == root_player
            )

            node = select_uct_child(
                node,
                exploration_constant=exploration_constant,
                maximize=maximizing,
            )

            state = node.state
            path.append(node)
            depth += 1

        # 2. Expansion.
        if not problem.is_terminal(state) and node.untried_actions:
            action_index = rng.randrange(len(node.untried_actions))
            action = node.untried_actions.pop(action_index)

            next_state = problem.apply_action(state, action)

            child = TreeNode(
                next_state,
                parent=node,
                action=action,
                untried_actions=(
                    list(problem.actions(next_state))
                    if not problem.is_terminal(next_state)
                    else []
                ),
            )

            node.add_child(child)

            node = child
            state = next_state
            path.append(node)
            depth += 1

            nodes_expanded += 1

        # 3. Simulation.
        value = simulate(state)

        # 4. Backpropagation.
        for visited_node in path:
            visited_node.update(value)

        nodes_visited += len(path)
        deepest_level = max(deepest_level, depth)

    if not root.children:
        raise RuntimeError("MCTS completed without expanding a root action.")

    best_child = max(
        root.children,
        key=lambda child: child.visits,
    )

    return MinimaxResult(
        best_action=best_child.action,
        value=best_child.mean_value,
        nodes_expanded=nodes_expanded,
        nodes_visited=nodes_visited,
        depth_reached=deepest_level,
    )


__all__ = [
    "monte_carlo_tree_search",
]
