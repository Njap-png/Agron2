import math

import pytest

from core.algorithms.tree_search.node import TreeNode
from core.algorithms.tree_search.uct import (
    select_uct_child,
    uct_score,
)


def make_parent():
    parent = TreeNode("parent")
    parent.visits = 10

    first = TreeNode("first", parent=parent)
    second = TreeNode("second", parent=parent)

    first.visits = 5
    first.value_sum = 4.0

    second.visits = 5
    second.value_sum = 2.0

    parent.add_child(first)
    parent.add_child(second)

    return parent, first, second


def test_uct_score_calculation():
    parent, first, _ = make_parent()

    expected = 0.8 + math.sqrt(2 * math.log(10) / 5)

    assert uct_score(first, parent.visits) == pytest.approx(expected)


def test_uct_score_minimizing_player():
    parent, first, _ = make_parent()

    expected = -0.8 + math.sqrt(2 * math.log(10) / 5)

    assert uct_score(
        first,
        parent.visits,
        maximize=False,
    ) == pytest.approx(expected)


def test_uct_score_unvisited_child_is_infinite():
    parent = TreeNode("parent")
    parent.visits = 3

    child = TreeNode("child", parent=parent)

    assert uct_score(child, parent.visits) == float("inf")


def test_uct_score_zero_exploration_constant():
    parent, first, _ = make_parent()

    assert uct_score(
        first,
        parent.visits,
        exploration_constant=0,
    ) == pytest.approx(first.mean_value)


def test_uct_score_rejects_invalid_parent_visits():
    child = TreeNode("child")

    for value in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="parent_visits"):
            uct_score(child, value)


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_uct_score_rejects_invalid_exploration_constant(value):
    child = TreeNode("child")

    with pytest.raises(ValueError, match="exploration_constant"):
        uct_score(child, 1, exploration_constant=value)


def test_uct_score_rejects_non_numeric_exploration_constant():
    with pytest.raises(TypeError, match="real number"):
        uct_score(
            TreeNode("child"),
            1,
            exploration_constant="high",
        )


def test_uct_score_rejects_invalid_maximize():
    with pytest.raises(TypeError, match="maximize"):
        uct_score(TreeNode("child"), 1, maximize=1)


def test_uct_score_rejects_child_visits_above_parent():
    parent = TreeNode("parent")
    parent.visits = 2

    child = TreeNode("child", parent=parent)
    child.visits = 3

    with pytest.raises(ValueError, match="Child visits"):
        uct_score(child, parent.visits)


def test_select_uct_child_prefers_unvisited_child():
    parent = TreeNode("parent")
    parent.visits = 5

    visited = TreeNode("visited", parent=parent)
    visited.visits = 5
    visited.value_sum = 5.0

    unvisited = TreeNode("unvisited", parent=parent)

    parent.add_child(visited)
    parent.add_child(unvisited)

    assert select_uct_child(parent) is unvisited


def test_select_uct_child_prefers_high_value_for_maximizer():
    parent, first, second = make_parent()

    assert select_uct_child(
        parent,
        exploration_constant=0,
        maximize=True,
    ) is first


def test_select_uct_child_prefers_low_value_for_minimizer():
    parent, first, second = make_parent()

    assert select_uct_child(
        parent,
        exploration_constant=0,
        maximize=False,
    ) is second


def test_select_uct_child_preserves_insertion_order_on_tie():
    parent = TreeNode("parent")
    parent.visits = 4

    first = TreeNode("first", parent=parent)
    second = TreeNode("second", parent=parent)

    first.visits = second.visits = 2
    first.value_sum = second.value_sum = 1.0

    parent.add_child(first)
    parent.add_child(second)

    assert select_uct_child(
        parent,
        exploration_constant=0,
    ) is first


def test_select_uct_child_rejects_leaf():
    with pytest.raises(ValueError, match="leaf"):
        select_uct_child(TreeNode("leaf"))


def test_select_uct_child_rejects_invalid_parent():
    with pytest.raises(TypeError, match="parent"):
        select_uct_child("invalid")


def test_select_uct_child_rejects_invalid_exploration_constant():
    parent, _, _ = make_parent()

    with pytest.raises(ValueError, match="exploration_constant"):
        select_uct_child(parent, exploration_constant=-1)
