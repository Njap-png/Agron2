from __future__ import annotations

from math import isfinite
from typing import Generic, Hashable, TypeVar


State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action", bound=Hashable)


def _validate_hashable(value: object, name: str) -> None:
    """Ensure a value can safely be used as a dictionary key."""

    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be hashable.") from exc


class TreeNode(Generic[State, Action]):
    """Mutable node used by classical tree-search algorithms."""

    def __init__(
        self,
        state: State,
        parent: TreeNode[State, Action] | None = None,
        action: Action | None = None,
        untried_actions: list[Action] | None = None,
    ) -> None:
        _validate_hashable(state, "state")

        if parent is not None and not isinstance(parent, TreeNode):
            raise TypeError("parent must be a TreeNode or None.")

        if untried_actions is not None:
            if not isinstance(untried_actions, list):
                raise TypeError("untried_actions must be a list or None.")

            for candidate in untried_actions:
                _validate_hashable(candidate, "action")

            if len(set(untried_actions)) != len(untried_actions):
                raise ValueError("untried_actions must not contain duplicates.")

        self.state = state
        self.parent = parent
        self.action = action
        self.children: list[TreeNode[State, Action]] = []
        self.untried_actions = (
            list(untried_actions) if untried_actions is not None else []
        )
        self.visits = 0
        self.value_sum = 0.0

    @property
    def is_root(self) -> bool:
        """Return whether this node has no parent."""

        return self.parent is None

    @property
    def is_leaf(self) -> bool:
        """Return whether this node has no children."""

        return not self.children

    @property
    def is_fully_expanded(self) -> bool:
        """Return whether every known legal action has been explored."""

        return not self.untried_actions

    @property
    def mean_value(self) -> float:
        """Return the average accumulated value."""

        if self.visits == 0:
            return 0.0

        return self.value_sum / self.visits

    def add_child(self, child: TreeNode[State, Action]) -> None:
        """Attach a child while preserving parent-child consistency."""

        if not isinstance(child, TreeNode):
            raise TypeError("child must be a TreeNode.")

        current = self

        while current is not None:
            if current is child:
                raise ValueError("Adding this child would create a cycle.")

            current = current.parent

        if child.parent is not self:
            raise ValueError(
                "The child's parent must reference this node."
            )

        if child in self.children:
            raise ValueError("This child is already attached.")

        self.children.append(child)

    def update(self, value: int | float) -> None:
        """Record one evaluation from the chosen value perspective."""

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Node values must be real numbers.")

        if not isfinite(value):
            raise ValueError("Node values must be finite.")

        new_value_sum = self.value_sum + float(value)

        if not isfinite(new_value_sum):
            raise ValueError("Accumulated node value must remain finite.")

        self.value_sum = new_value_sum
        self.visits += 1


__all__ = ["TreeNode"]
