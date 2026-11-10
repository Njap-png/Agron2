import pytest

from core.algorithms.tree_search.node import TreeNode


def test_node_initialization():
    node = TreeNode("root")

    assert node.state == "root"
    assert node.parent is None
    assert node.action is None
    assert node.children == []
    assert node.untried_actions == []
    assert node.visits == 0
    assert node.value_sum == 0.0


def test_node_initialization_with_actions():
    node = TreeNode("root", untried_actions=["left", "right"])

    assert node.untried_actions == ["left", "right"]
    assert not node.is_fully_expanded


def test_node_rejects_unhashable_state():
    with pytest.raises(TypeError, match="hashable"):
        TreeNode([])


def test_node_rejects_invalid_parent():
    with pytest.raises(TypeError, match="TreeNode"):
        TreeNode("child", parent="root")


def test_node_rejects_non_list_untried_actions():
    with pytest.raises(TypeError, match="list"):
        TreeNode("root", untried_actions=("left", "right"))


def test_node_rejects_unhashable_action():
    with pytest.raises(TypeError, match="hashable"):
        TreeNode("root", untried_actions=[["move"]])


def test_node_rejects_duplicate_actions():
    with pytest.raises(ValueError, match="duplicates"):
        TreeNode("root", untried_actions=["left", "left"])


def test_root_and_leaf_properties():
    root = TreeNode("root")

    assert root.is_root
    assert root.is_leaf


def test_child_attachment():
    root = TreeNode("root")
    child = TreeNode("child", parent=root, action="move")

    root.add_child(child)

    assert root.children == [child]
    assert child.parent is root
    assert not root.is_leaf


def test_child_attachment_requires_correct_parent():
    root = TreeNode("root")
    another_root = TreeNode("another")
    child = TreeNode("child", parent=another_root)

    with pytest.raises(ValueError, match="parent"):
        root.add_child(child)


def test_child_attachment_rejects_duplicate_child():
    root = TreeNode("root")
    child = TreeNode("child", parent=root)

    root.add_child(child)

    with pytest.raises(ValueError, match="already attached"):
        root.add_child(child)


def test_child_attachment_prevents_cycles():
    root = TreeNode("root")
    child = TreeNode("child", parent=root)
    root.add_child(child)

    with pytest.raises(ValueError, match="cycle"):
        child.add_child(root)


def test_expansion_status():
    node = TreeNode("root", untried_actions=["move"])

    assert not node.is_fully_expanded

    node.untried_actions.pop()

    assert node.is_fully_expanded


def test_update_records_statistics():
    node = TreeNode("root")

    node.update(1)
    node.update(0.5)
    node.update(-0.5)

    assert node.visits == 3
    assert node.value_sum == 1.0
    assert node.mean_value == pytest.approx(1 / 3)


def test_unvisited_mean_value_is_zero():
    assert TreeNode("root").mean_value == 0.0


@pytest.mark.parametrize("value", [True, "1", None])
def test_update_rejects_non_numeric_values(value):
    node = TreeNode("root")

    with pytest.raises(TypeError, match="real numbers"):
        node.update(value)


@pytest.mark.parametrize(
    "value",
    [float("inf"), float("-inf"), float("nan")],
)
def test_update_rejects_non_finite_values(value):
    node = TreeNode("root")

    with pytest.raises(ValueError, match="finite"):
        node.update(value)


def test_update_rejects_accumulation_overflow():
    node = TreeNode("root")
    node.update(1e308)

    with pytest.raises(ValueError, match="Accumulated"):
        node.update(1e308)

    assert node.visits == 1
    assert node.value_sum == 1e308


def test_untried_actions_are_copied():
    actions = ["left", "right"]
    node = TreeNode("root", untried_actions=actions)

    actions.clear()

    assert node.untried_actions == ["left", "right"]
