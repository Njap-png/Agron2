from __future__ import annotations

from math import isfinite, log, sqrt
from typing import Generic, TypeVar

from .node import TreeNode


State = TypeVar("State")
Action = TypeVar("Action")


def uct_score(
    child: TreeNode[State, Action],
    parent_visits: int,
    exploration_constant: float = 2 ** 0.5,
    maximize: bool = True,
) -> float:
    """Calculate the UCT score of a child node.

    Args:
        child: Candidate child node.
        parent_visits: Number of visits to its parent.
        exploration_constant: Controls exploration strength.
        maximize: Whether the current player maximizes the
            stored value perspective.

    Returns:
        UCT score. Unvisited children receive positive infinity.
    """

    if not isinstance(child, TreeNode):
        raise TypeError("child must be a TreeNode.")

    if (
        isinstance(parent_visits, bool)
        or not isinstance(parent_visits, int)
        or parent_visits < 1
    ):
        raise ValueError("parent_visits must be a positive integer.")

    if (
        isinstance(exploration_constant, bool)
        or not isinstance(exploration_constant, (int, float))
    ):
        raise TypeError("exploration_constant must be a real number.")

    if not isfinite(exploration_constant) or exploration_constant < 0:
        raise ValueError(
            "exploration_constant must be finite and nonnegative."
        )

    if not isinstance(maximize, bool):
        raise TypeError("maximize must be a boolean.")

    if child.visits == 0:
        return float("inf")

    if child.visits > parent_visits:
        raise ValueError("Child visits cannot exceed parent visits.")

    exploitation = child.mean_value if maximize else -child.mean_value

    exploration = exploration_constant * sqrt(
        log(parent_visits) / child.visits
    )

    return exploitation + exploration


def select_uct_child(
    parent: TreeNode[State, Action],
    exploration_constant: float = 2 ** 0.5,
    maximize: bool = True,
) -> TreeNode[State, Action]:
    """Select the child with the highest UCT score.

    Ties are resolved by preserving child insertion order.
    """

    if not isinstance(parent, TreeNode):
        raise TypeError("parent must be a TreeNode.")

    if not parent.children:
        raise ValueError("Cannot select a child from a leaf node.")

    return max(
        parent.children,
        key=lambda child: uct_score(
            child,
            parent.visits,
            exploration_constant,
            maximize,
        ),
    )


__all__ = [
    "uct_score",
    "select_uct_child",
]
